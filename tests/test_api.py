from __future__ import annotations

import io
import json
import time
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from paperstruct.api import create_app
from paperstruct.config import Settings


def make_client(tmp_path: Path, **overrides: object) -> tuple[TestClient, Settings, object]:
    defaults: dict[str, object] = {
        "data_dir": tmp_path / "data",
        "cache_dir": tmp_path / "cache",
        "ollama_url": "http://127.0.0.1:9",
        "web_dist": tmp_path / "web",
        "page_batch_size": 2,
    }
    defaults.update(overrides)
    settings = Settings(**defaults)  # type: ignore[arg-type]
    app = create_app(settings)
    client = TestClient(app)
    return client, settings, app


def upload(client: TestClient, source: Path | bytes, filename: str = "document.pdf"):
    data = source.read_bytes() if isinstance(source, Path) else source
    return client.post("/api/v1/documents", files={"file": (filename, data, "application/pdf")})


def heuristic_body(**overrides: object) -> dict[str, object]:
    body: dict[str, object] = {"layout": "heuristic", "ocr": "never", "formulas": False}
    body.update(overrides)
    return body


class FakeTranslationProvider:
    provider_id = "openai"
    display_name = "Fake Translator"
    remote = True

    def status(self) -> dict[str, object]:
        return {
            "provider": self.provider_id,
            "provider_name": self.display_name,
            "remote": True,
            "available": True,
            "ready": True,
            "url": "https://example.test/v1",
            "models": ["fake-model"],
            "default_model": "fake-model",
            "error": None,
        }

    def list_models(self) -> list[str]:
        return ["fake-model"]

    def resolve_model(self, requested: str | None = None) -> str:
        return requested or "fake-model"

    def chat(self, messages, model, **kwargs) -> str:  # type: ignore[no-untyped-def]
        content = messages[-1]["content"]
        if kwargs.get("format") == "json" and "Translate every value" in content:
            mapping = json.loads(content.split("\n\n", 1)[-1])
            return json.dumps({key: f"ES {value}" for key, value in mapping.items()}, ensure_ascii=False)
        return "Translated answer"


def wait_job(client: TestClient, job_id: str, timeout: float = 20.0) -> dict[str, object]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(f"/api/v1/jobs/{job_id}")
        assert response.status_code == 200
        job = response.json()
        if job["status"] in {"succeeded", "failed", "cancelled"}:
            return job
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not finish within {timeout}s")


@pytest.fixture
def api(tmp_path: Path):
    client, settings, app = make_client(tmp_path)
    with client:
        yield client, settings, app
    client.close()


def test_health_info_models_and_request_ids(api) -> None:
    client, _settings, _app = api
    health = client.get("/api/v1/health", headers={"X-Request-ID": "req-abc"})
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.headers["X-Request-ID"] == "req-abc"
    health2 = client.get("/api/v1/health")
    assert health2.headers["X-Request-ID"]

    info = client.get("/api/v1/info")
    assert info.status_code == 200
    data = info.json()
    assert data["name"] == "paperstruct"
    assert data["schema_version"] == "1.0"
    assert {entry["name"] for entry in data["layout_backends"]} == {"pp-doclayout-v4", "heuristic"}
    assert data["capabilities"]["ocr"] is True
    assert isinstance(data["capabilities"]["table_model"], bool)
    assert data["ai"]["available"] is False
    assert data["ai"]["provider"] == "ollama"
    assert data["limits"]["max_upload_mb"] is None
    assert data["limits"]["max_pages"] is None
    assert data["ui_available"] is False

    models = client.get("/api/v1/models").json()
    assert any(model["name"] == "pp-doclayout-v4" for model in models["models"])
    assert any(model["name"] == "slanet-plus" and model["kind"] == "table" for model in models["models"])

    root = client.get("/")
    assert root.status_code == 200 and root.json()["name"] == "Paperstruct"
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    assert "/api/v1/documents/{document_id}/analyze" in schema["paths"]


def test_upload_validation_and_not_analyzed_errors(api, fixtures: Path) -> None:
    client, _settings, _app = api
    bad = upload(client, fixtures / "error.pdf", "broken.pdf")
    assert bad.status_code == 422
    payload = bad.json()
    assert payload["error"]["code"] == "invalid_pdf"
    assert payload["request_id"] == bad.headers["X-Request-ID"]

    empty = upload(client, b"", "empty.pdf")
    assert empty.status_code == 422 and empty.json()["error"]["code"] == "invalid_pdf"

    valid = upload(client, fixtures / "test.pdf", "test.pdf")
    assert valid.status_code == 201
    record = valid.json()
    document_id = record["id"]
    assert record["filename"] == "test.pdf"
    assert record["page_count"] == 1
    assert record["status"] == "uploaded" and record["analyzed"] is False

    not_ready = client.get(f"/api/v1/documents/{document_id}")
    assert not_ready.status_code == 409
    assert not_ready.json()["error"]["code"] == "document_not_analyzed"
    convert_not_ready = client.post(f"/api/v1/documents/{document_id}/convert", json={"format": "markdown"})
    assert convert_not_ready.status_code == 409

    missing = client.post("/api/v1/documents/does-not-exist/analyze", json=heuristic_body())
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "document_not_found"

    listing = client.get("/api/v1/documents").json()
    assert listing["total"] == 1 and listing["documents"][0]["id"] == document_id


def test_default_upload_has_no_size_or_page_limits(api, fixtures: Path) -> None:
    client, settings, _app = api
    assert settings.max_upload_mb is None and settings.max_pages is None
    uploaded = upload(client, fixtures / "some_empty_pages.pdf", "many.pdf")
    assert uploaded.status_code == 201
    assert uploaded.json()["page_count"] == 5


def test_upload_limits(tmp_path: Path, fixtures: Path) -> None:
    client, _settings, _app = make_client(tmp_path, max_upload_mb=1, max_pages=2)
    with client:
        too_big = upload(client, b"%PDF-1.4\n" + b"0" * (1024 * 1024 + 10), "big.pdf")
        assert too_big.status_code == 413
        assert too_big.json()["error"]["code"] == "file_too_large"
        too_many_pages = upload(client, fixtures / "some_empty_pages.pdf", "many.pdf")
        assert too_many_pages.status_code == 422
        assert too_many_pages.json()["error"]["code"] == "too_many_pages"


def test_sync_analyze_page_images_edit_and_export(api, fixtures: Path) -> None:
    client, _settings, _app = api
    uploaded = upload(client, fixtures / "test.pdf", "test.pdf").json()
    document_id = uploaded["id"]

    analyzed = client.post(f"/api/v1/documents/{document_id}/analyze", json=heuristic_body())
    assert analyzed.status_code == 200, analyzed.text
    document = analyzed.json()
    assert document["id"] == document_id
    assert document["page_count"] == 1
    assert document["title"] == "Document Big Centered Title"
    assert document["pages"][0]["image"] == f"/api/v1/documents/{document_id}/pages/1/image"
    assert any(segment["type"] == "list_item" for segment in document["pages"][0]["segments"])

    fetched = client.get(f"/api/v1/documents/{document_id}")
    assert fetched.status_code == 200
    assert fetched.json()["title"] == "Document Big Centered Title"

    pdf_response = client.get(f"/api/v1/documents/{document_id}/pdf")
    assert pdf_response.status_code == 200
    assert pdf_response.headers["content-type"] == "application/pdf"
    assert pdf_response.content.startswith(b"%PDF-")

    image = client.get(f"/api/v1/documents/{document_id}/pages/1/image?dpi=96&format=png")
    assert image.status_code == 200
    assert image.headers["content-type"] == "image/png"
    assert image.content.startswith(b"\x89PNG")
    jpeg = client.get(f"/api/v1/documents/{document_id}/pages/1/image")
    assert jpeg.headers["content-type"] == "image/jpeg" and jpeg.content.startswith(b"\xff\xd8")
    missing_page = client.get(f"/api/v1/documents/{document_id}/pages/9/image")
    assert missing_page.status_code == 404 and missing_page.json()["error"]["code"] == "page_not_found"

    markdown = client.post(f"/api/v1/documents/{document_id}/convert", json={"format": "markdown", "toc": True})
    assert markdown.status_code == 200
    assert markdown.headers["content-type"].startswith("text/markdown")
    assert "attachment; filename=\"test.md\"" in markdown.headers["content-disposition"]
    assert "# Document Big Centered Title" in markdown.text
    assert "- FORMULA" in markdown.text

    html = client.post(f"/api/v1/documents/{document_id}/convert?format=html", json={})
    assert html.status_code == 200 and html.headers["content-type"].startswith("text/html")
    assert "<!doctype html>" in html.text
    as_json = client.post(f"/api/v1/documents/{document_id}/convert", json={"format": "json"})
    assert as_json.status_code == 200 and as_json.json()["title"] == "Document Big Centered Title"
    bundle = client.post(f"/api/v1/documents/{document_id}/convert", json={"format": "zip"})
    assert bundle.status_code == 200 and bundle.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(bundle.content)) as archive:
        names = set(archive.namelist())
    assert {"test.md", "test.html", "test.json"} <= names

    # Edit the canonical document (including computed fields in the payload).
    edited = fetched.json()
    edited["pages"][0]["segments"][0]["text"] = "Edited Centered Title"
    edited["pages"][0]["segments"].pop()
    put = client.put(f"/api/v1/documents/{document_id}", json=edited)
    assert put.status_code == 200, put.text
    assert put.json()["title"] == "Edited Centered Title"
    assert len(put.json()["pages"][0]["segments"]) == len(edited["pages"][0]["segments"])
    assert client.get(f"/api/v1/documents/{document_id}").json()["title"] == "Edited Centered Title"
    edited_markdown = client.post(f"/api/v1/documents/{document_id}/convert", json={"format": "markdown"})
    assert "# Edited Centered Title" in edited_markdown.text

    wrong = dict(edited, id="some-other-id")
    mismatch = client.put(f"/api/v1/documents/{document_id}", json=wrong)
    assert mismatch.status_code == 422 and mismatch.json()["error"]["code"] == "document_id_mismatch"


def test_background_analyze_job_and_cancel(api, fixtures: Path) -> None:
    client, _settings, _app = api
    document_id = upload(client, fixtures / "table.pdf", "table.pdf").json()["id"]
    response = client.post(
        f"/api/v1/documents/{document_id}/analyze?async=true", json=heuristic_body()
    )
    assert response.status_code == 202
    job = response.json()
    assert job["id"] and response.headers["location"] == f"/api/v1/jobs/{job['id']}"
    finished = wait_job(client, job["id"])
    assert finished["status"] == "succeeded", finished
    assert finished["progress"] == 100
    assert finished["result"]["page_count"] == 1
    assert finished["result"]["pages"][0]["segments"][0]["type"] == "table"
    assert finished["error"] is None

    document = client.get(f"/api/v1/documents/{document_id}")
    assert document.status_code == 200

    jobs = client.get("/api/v1/jobs", params={"document_id": document_id}).json()
    assert jobs["total"] >= 1

    ghost = client.get("/api/v1/jobs/missing-job")
    assert ghost.status_code == 404 and ghost.json()["error"]["code"] == "job_not_found"
    no_artifact = client.get(f"/api/v1/jobs/{job['id']}/artifact")
    assert no_artifact.status_code == 404 and no_artifact.json()["error"]["code"] == "artifact_not_found"

    # Queued jobs can be cancelled.
    queued = _app.state.storage.create_job(document_id, "ocr", {"lang": "en"})  # type: ignore[attr-defined]
    cancelled = client.post(f"/api/v1/jobs/{queued.id}/cancel")
    assert cancelled.status_code == 200 and cancelled.json()["status"] == "cancelled"


def test_auto_async_for_documents_over_sync_limit(tmp_path: Path, fixtures: Path) -> None:
    client, _settings, _app = make_client(tmp_path, sync_page_limit=1)
    with client:
        document_id = upload(client, fixtures / "some_empty_pages.pdf", "sparse.pdf").json()["id"]
        response = client.post(f"/api/v1/documents/{document_id}/analyze", json=heuristic_body())
        assert response.status_code == 202
        finished = wait_job(client, response.json()["id"], timeout=30)
        assert finished["status"] == "succeeded"
        assert finished["result"]["page_count"] == 5


def test_remote_provider_info_without_key(tmp_path: Path) -> None:
    settings = Settings(
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        ai_provider="openai",
        web_dist=tmp_path / "web",
    )
    with TestClient(create_app(settings)) as client:
        response = client.get("/api/v1/info")
        assert response.status_code == 200
        payload = response.json()
        assert payload["ai"]["provider"] == "openai"
        assert payload["ai"]["available"] is False
        assert "PAPERSTRUCT_AI_API_KEY" in payload["ai"]["error"]
        assert payload["capabilities"]["assistant"] is False


def test_ai_endpoints_use_injected_provider(tmp_path: Path, fixtures: Path) -> None:
    from paperstruct.providers import AIProvider

    class FakeCloudProvider:
        provider_id = "openai"
        display_name = "Fake Cloud"
        remote = True

        def status(self) -> dict[str, object]:
            return {
                "provider": self.provider_id,
                "provider_name": self.display_name,
                "remote": True,
                "available": True,
                "ready": True,
                "url": "https://example.test/v1",
                "models": ["fake-model"],
                "default_model": "fake-model",
                "error": None,
            }

        def list_models(self) -> list[str]:
            return ["fake-model"]

        def resolve_model(self, requested: str | None = None) -> str:
            return requested or "fake-model"

        def chat(self, messages, model, **kwargs) -> str:  # type: ignore[no-untyped-def]
            return "Document Big Centered Title [p.1]."

        async def astream_chat(self, messages, model, **kwargs):  # type: ignore[no-untyped-def]
            yield "Title "
            yield "[p.1]."

    provider: AIProvider = FakeCloudProvider()  # type: ignore[assignment]
    settings = Settings(
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        web_dist=tmp_path / "web",
        page_batch_size=2,
    )
    with TestClient(create_app(settings, ai_provider=provider)) as client:
        info = client.get("/api/v1/info").json()
        assert info["ai"]["provider"] == "openai"
        assert info["ai"]["remote"] is True
        assert info["capabilities"]["assistant"] is True

        document_id = upload(client, fixtures / "test.pdf", "test.pdf").json()["id"]
        analyzed = client.post(f"/api/v1/documents/{document_id}/analyze", json=heuristic_body())
        assert analyzed.status_code == 200

        chat = client.post(
            f"/api/v1/documents/{document_id}/chat",
            json={"question": "What is the title?"},
        )
        assert chat.status_code == 200
        payload = chat.json()
        assert "Document Big Centered Title" in payload["answer"]
        assert payload["citations"]

        stream = client.post(
            f"/api/v1/documents/{document_id}/chat/stream",
            json={"question": "What is the title?"},
        )
        assert stream.status_code == 200
        assert '"type": "token"' in stream.text
        assert '"type": "citations"' in stream.text
        assert '"type": "done"' in stream.text


def test_ai_endpoints_degrade_when_ollama_unavailable(api, fixtures: Path) -> None:
    client, _settings, _app = api
    document_id = upload(client, fixtures / "test.pdf", "test.pdf").json()["id"]
    client.post(f"/api/v1/documents/{document_id}/analyze", json=heuristic_body())

    chat = client.post(f"/api/v1/documents/{document_id}/chat", json={"question": "What is this?"})
    assert chat.status_code == 503
    assert chat.json()["error"]["code"] == "ai_unavailable"
    stream = client.post(f"/api/v1/documents/{document_id}/chat/stream", json={"question": "What is this?"})
    assert stream.status_code == 503 and stream.json()["error"]["code"] == "ai_unavailable"
    translate = client.post(f"/api/v1/documents/{document_id}/translate", json={"target_lang": "es"})
    assert translate.status_code == 503 and translate.json()["error"]["code"] == "ai_unavailable"
    review = client.post(f"/api/v1/documents/{document_id}/ai/review", json={})
    assert review.status_code == 503 and review.json()["error"]["code"] == "ai_unavailable"

    bad_lang = client.post(f"/api/v1/documents/{document_id}/translate", json={"target_lang": "../../x"})
    assert bad_lang.status_code == 422 and bad_lang.json()["error"]["code"] == "invalid_language"
    bad_ocr_lang = client.post(f"/api/v1/documents/{document_id}/ocr", json={"lang": "klingon"})
    assert bad_ocr_lang.status_code == 422 and bad_ocr_lang.json()["error"]["code"] == "invalid_language"


def test_delete_document_and_not_found(api, fixtures: Path) -> None:
    client, _settings, _app = api
    document_id = upload(client, fixtures / "test.pdf").json()["id"]
    client.post(f"/api/v1/documents/{document_id}/analyze", json=heuristic_body())
    deleted = client.delete(f"/api/v1/documents/{document_id}")
    assert deleted.status_code == 204 and deleted.content == b""
    gone = client.get(f"/api/v1/documents/{document_id}")
    assert gone.status_code == 404 and gone.json()["error"]["code"] == "document_not_found"
    assert client.get("/api/v1/documents").json()["total"] == 0
    assert client.delete(f"/api/v1/documents/{document_id}").status_code == 404


def test_validation_error_envelope_and_unknown_routes(api) -> None:
    client, _settings, _app = api
    response = client.post(
        "/api/v1/documents",
        files={"file": ("test.pdf", b"%PDF", "application/pdf")},
    )
    assert response.status_code == 422 and response.json()["error"]["code"] == "invalid_pdf"

    request_id = "client-supplied-42"
    invalid = client.post(
        "/api/v1/documents/nope/analyze",
        content="{bad json",
        headers={"Content-Type": "application/json", "X-Request-ID": request_id},
    )
    # Document existence is checked inside the route, but malformed JSON is rejected first.
    assert invalid.status_code == 422
    payload = invalid.json()
    assert payload["error"]["code"] == "validation_error"
    assert payload["request_id"] == request_id
    assert invalid.headers["X-Request-ID"] == request_id

    unknown_api = client.get("/api/v1/does-not-exist")
    assert unknown_api.status_code == 404 and unknown_api.json()["error"]["code"] == "not_found"
    unknown_web = client.get("/no-such-page")
    assert unknown_web.status_code == 404


def test_table_model_option_validation_and_disable(api, fixtures: Path) -> None:
    client, _settings, _app = api
    document_id = upload(client, fixtures / "table.pdf").json()["id"]
    result = client.post(
        f"/api/v1/documents/{document_id}/analyze",
        json=heuristic_body(table_model="never"),
    )
    assert result.status_code == 200, result.text
    assert result.json()["analysis"]["table_model"] is None
    assert "<th>Column 1</th>" in result.json()["pages"][0]["segments"][0]["html"]
    invalid = client.post(
        f"/api/v1/documents/{document_id}/analyze",
        json=heuristic_body(table_model="bogus"),
    )
    assert invalid.status_code == 422
    assert invalid.json()["error"]["code"] == "validation_error"


def test_translations_are_saved_and_available_after_restart(tmp_path: Path, fixtures: Path) -> None:
    provider = FakeTranslationProvider()
    settings = Settings(
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        web_dist=tmp_path / "web",
        page_batch_size=2,
    )
    with TestClient(create_app(settings, ai_provider=provider)) as client:  # type: ignore[arg-type]
        document_id = upload(client, fixtures / "test.pdf", "test.pdf").json()["id"]
        assert client.post(
            f"/api/v1/documents/{document_id}/analyze", json=heuristic_body()
        ).status_code == 200
        response = client.post(
            f"/api/v1/documents/{document_id}/translate",
            json={"target_lang": "es"},
        )
        assert response.status_code == 200, response.text
        translated = response.json()
        translation_id = translated["translation_id"]
        assert translation_id
        assert translated["target_lang"] == "es"
        assert translated["language_name"] == "Spanish"
        assert translated["model"] == "fake-model"
        assert translated["created_at"]
        assert "ES Document Big Centered Title" in translated["markdown"]
        assert "es document big centered title" in translated["html"].lower()
        assert translated["document"]["pages"][0]["segments"][0]["text"].startswith("ES ")

        listed = client.get(f"/api/v1/documents/{document_id}/translations")
        assert listed.status_code == 200
        listing = listed.json()
        assert listing["document_id"] == document_id
        assert listing["total"] == 1
        assert listing["translations"][0]["id"] == translation_id
        assert listing["translations"][0]["language_name"] == "Spanish"

    with TestClient(create_app(settings, ai_provider=provider)) as restarted:  # type: ignore[arg-type]
        listed = restarted.get(f"/api/v1/documents/{document_id}/translations")
        assert listed.status_code == 200
        assert listed.json()["total"] == 1
        assert listed.json()["translations"][0]["id"] == translation_id

        opened = restarted.get(
            f"/api/v1/documents/{document_id}/translations/{translation_id}"
        )
        assert opened.status_code == 200
        restored = opened.json()
        assert restored["translation_id"] == translation_id
        assert restored["created_at"] == translated["created_at"]
        assert restored["markdown"] == translated["markdown"]
        assert restored["html"] == translated["html"]
        assert restored["document"] == translated["document"]

        missing = restarted.get(
            f"/api/v1/documents/{document_id}/translations/not-a-real-translation"
        )
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "translation_not_found"

        deleted = restarted.delete(f"/api/v1/documents/{document_id}")
        assert deleted.status_code == 204
        gone = restarted.get(f"/api/v1/documents/{document_id}/translations")
        assert gone.status_code == 404
        assert gone.json()["error"]["code"] == "document_not_found"


def test_saved_translation_can_be_deleted(tmp_path: Path, fixtures: Path) -> None:
    provider = FakeTranslationProvider()
    settings = Settings(
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        web_dist=tmp_path / "web",
        page_batch_size=2,
    )
    with TestClient(create_app(settings, ai_provider=provider)) as client:  # type: ignore[arg-type]
        document_id = upload(client, fixtures / "test.pdf", "test.pdf").json()["id"]
        assert client.post(f"/api/v1/documents/{document_id}/analyze", json=heuristic_body()).status_code == 200
        translated = client.post(
            f"/api/v1/documents/{document_id}/translate",
            json={"target_lang": "es"},
        ).json()
        translation_id = translated["translation_id"]
        deleted = client.delete(f"/api/v1/documents/{document_id}/translations/{translation_id}")
        assert deleted.status_code == 204
        assert deleted.content == b""
        listing = client.get(f"/api/v1/documents/{document_id}/translations").json()
        assert listing["total"] == 0
        missing = client.delete(f"/api/v1/documents/{document_id}/translations/{translation_id}")
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "translation_not_found"


def test_async_translation_job_is_saved(tmp_path: Path, fixtures: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = FakeTranslationProvider()
    monkeypatch.setattr("paperstruct.jobs.create_ai_provider", lambda _settings: provider)
    settings = Settings(
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        web_dist=tmp_path / "web",
        page_batch_size=2,
    )
    with TestClient(create_app(settings, ai_provider=provider)) as client:  # type: ignore[arg-type]
        document_id = upload(client, fixtures / "test.pdf", "test.pdf").json()["id"]
        assert client.post(
            f"/api/v1/documents/{document_id}/analyze", json=heuristic_body()
        ).status_code == 200
        started = client.post(
            f"/api/v1/documents/{document_id}/translate?async=true",
            json={"target_lang": "fr"},
        )
        assert started.status_code == 202
        job = wait_job(client, started.json()["id"])
        assert job["status"] == "succeeded", job
        result = job["result"]
        assert result["translation_id"]
        assert result["target_lang"] == "fr"
        assert result["language_name"] == "French"
        listed = client.get(f"/api/v1/documents/{document_id}/translations").json()
        assert listed["total"] == 1
        assert listed["translations"][0]["id"] == result["translation_id"]


@pytest.mark.slow
@pytest.mark.integration
def test_table_model_analysis_job_via_api(tmp_path: Path, fixtures: Path) -> None:
    from platformdirs import user_cache_dir

    from paperstruct.table_models import table_model_available

    if not table_model_available():
        pytest.skip("optional table extra is not installed")
    client, _settings, _app = make_client(
        tmp_path,
        cache_dir=Path(user_cache_dir("paperstruct", "paperstruct")),
    )
    with client:
        document_id = upload(client, fixtures / "table.pdf").json()["id"]
        response = client.post(
            f"/api/v1/documents/{document_id}/analyze?async=true",
            json=heuristic_body(table_model="always"),
        )
        assert response.status_code == 202
        job = wait_job(client, response.json()["id"], timeout=60)
        assert job["status"] == "succeeded", job
        result = job["result"]
        assert result["analysis"]["table_model"] == "slanet-plus"
        segment = result["pages"][0]["segments"][0]
        assert segment["type"] == "table"
        assert segment["html"].startswith("<table><thead>")
        assert "Column 1" in segment["html"] and "Data 2B" in segment["html"]


def test_invalid_layout_option_returns_validation_error(api, fixtures: Path) -> None:
    client, _settings, _app = api
    document_id = upload(client, fixtures / "test.pdf").json()["id"]
    response = client.post(
        f"/api/v1/documents/{document_id}/analyze",
        json={"layout": "wizard", "ocr": "never"},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


@pytest.mark.slow
@pytest.mark.integration
def test_ocr_job_creates_searchable_pdf(tmp_path: Path, fixtures: Path) -> None:
    import pdfplumber

    client, _settings, _app = make_client(tmp_path)
    with client:
        document_id = upload(client, fixtures / "ocr-sample-english.pdf", "scan.pdf").json()["id"]
        response = client.post(f"/api/v1/documents/{document_id}/ocr", json={"lang": "en"})
        assert response.status_code == 202
        job = wait_job(client, response.json()["id"], timeout=90)
        assert job["status"] == "succeeded", job
        assert job["artifact_url"]
        assert job["result"]["language"] == "en"
        assert job["result"]["pages"][0]["lines"]
        artifact = client.get(job["artifact_url"])
        assert artifact.status_code == 200
        assert artifact.headers["content-type"] == "application/pdf"
        assert artifact.content.startswith(b"%PDF-")
        with pdfplumber.open(io.BytesIO(artifact.content)) as pdf:
            text = " ".join((page.extract_text() or "") for page in pdf.pages)
        assert "Test text OCR" in text.replace("\n", " ")


@pytest.mark.slow
@pytest.mark.integration
def test_neural_analyze_job_via_api(tmp_path: Path, fixtures: Path) -> None:
    # Reuse the user cache so slow tests do not re-download the layout model.
    from platformdirs import user_cache_dir

    client, _settings, _app = make_client(
        tmp_path,
        cache_dir=Path(user_cache_dir("paperstruct", "paperstruct")),
    )
    with client:
        document_id = upload(client, fixtures / "test.pdf", "test.pdf").json()["id"]
        response = client.post(
            f"/api/v1/documents/{document_id}/analyze?async=true",
            json={"ocr": "never", "formulas": False},
        )
        assert response.status_code == 202
        job = wait_job(client, response.json()["id"], timeout=120)
        assert job["status"] == "succeeded", job
        result = job["result"]
        assert result["analysis"]["backend"] == "pp-doclayout-v4"
        assert result["title"] == "Document Big Centered Title"
        assert any(seg["type"] == "list_item" for seg in result["pages"][0]["segments"])
