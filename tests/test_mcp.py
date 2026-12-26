from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _tool_payload(result: Any) -> dict[str, Any]:
    structured = getattr(result, "structuredContent", None)
    if isinstance(structured, dict):
        inner = structured.get("result")
        return inner if isinstance(inner, dict) else structured
    for item in result.content:
        text = getattr(item, "text", None)
        if isinstance(text, str):
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
    raise AssertionError(f"Unexpected MCP tool result: {result!r}")


async def _exercise_mcp(tmp_path: Path) -> None:
    env = {key: value for key, value in os.environ.items() if not key.startswith("PAPERSTRUCT_")}
    env.update(
        {
            "PAPERSTRUCT_DATA_DIR": str(tmp_path / "data"),
            "PAPERSTRUCT_CACHE_DIR": str(tmp_path / "cache"),
            "PAPERSTRUCT_LOG_LEVEL": "WARNING",
        }
    )
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "paperstruct", "mcp"],
        env=env,
        cwd=str(tmp_path),
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        initialized = await session.initialize()
        assert initialized.serverInfo.name == "Paperstruct"
        tools = await session.list_tools()
        tools_by_name = {tool.name: tool for tool in tools.tools}
        assert {
            "list_documents",
            "analyze_pdf",
            "get_document_summary",
            "search_document",
            "export_document",
        } <= tools_by_name.keys()

        expected_annotations = {
            "list_documents": (True, False, True, False),
            "analyze_pdf": (False, False, False, True),
            "get_document_summary": (True, False, True, False),
            "search_document": (True, False, True, False),
            "export_document": (False, True, True, False),
        }
        for name, expected in expected_annotations.items():
            annotations = tools_by_name[name].annotations
            assert annotations is not None, f"{name} must declare tool annotations"
            actual = (
                annotations.readOnlyHint,
                annotations.destructiveHint,
                annotations.idempotentHint,
                annotations.openWorldHint,
            )
            assert actual == expected, f"{name} annotations {actual!r} != {expected!r}"

        listed = _tool_payload(await session.call_tool("list_documents", {}))
        assert listed["documents"] == []

        analyzed = _tool_payload(
            await session.call_tool(
                "analyze_pdf",
                {
                    "path": str(FIXTURES / "test.pdf"),
                    "layout": "heuristic",
                    "ocr": "never",
                    "tables": False,
                    "formulas": False,
                },
            )
        )
        document_id = analyzed["document_id"]
        assert analyzed["page_count"] == 1
        assert analyzed["segment_count"] >= 1
        assert analyzed["analysis"]["backend"] == "heuristic"

        listed = _tool_payload(await session.call_tool("list_documents", {"limit": 5}))
        assert [item["document_id"] for item in listed["documents"]] == [document_id]

        summary = _tool_payload(
            await session.call_tool("get_document_summary", {"document_id": document_id})
        )
        assert summary["document_id"] == document_id
        assert isinstance(summary["headings"], list)

        found = _tool_payload(
            await session.call_tool(
                "search_document",
                {"document_id": document_id, "query": "Lorem Ipsum", "top_k": 3},
            )
        )
        assert found["results"]
        assert all(0 < item["page"] <= 1 for item in found["results"])
        assert all(item["segment_id"] for item in found["results"])

        page = _tool_payload(
            await session.call_tool(
                "search_document",
                {"document_id": document_id, "page": 1},
            )
        )
        assert page["page"] == 1
        assert page["segments"]

        exported = _tool_payload(
            await session.call_tool(
                "export_document",
                {
                    "document_id": document_id,
                    "format": "md",
                    "output_path": str(tmp_path / "exports"),
                    "toc": True,
                },
            )
        )
        output = Path(exported["path"])
        assert output.parent == (tmp_path / "exports").resolve()
        assert output.suffix == ".md"
        assert output.exists()
        assert "Lorem" in output.read_text(encoding="utf-8")
        assert exported["bytes"] == output.stat().st_size
        assert exported["excerpt"]

        zip_export = _tool_payload(
            await session.call_tool(
                "export_document",
                {"document_id": document_id, "format": "zip", "output_path": str(tmp_path / "out.zip")},
            )
        )
        assert Path(zip_export["path"]).read_bytes()[:2] == b"PK"

        missing = await session.call_tool("get_document_summary", {"document_id": "missing"})
        assert missing.isError
        missing_text = " ".join(getattr(item, "text", "") for item in missing.content)
        assert "not found" in missing_text.lower()

        bad_page = await session.call_tool(
            "search_document", {"document_id": document_id, "page": 99}
        )
        assert bad_page.isError


def test_mcp_stdio_round_trip(tmp_path: Path) -> None:
    asyncio.run(_exercise_mcp(tmp_path))


def test_mcp_module_import_has_no_stdout_side_effects() -> None:
    import subprocess

    env = {key: value for key, value in os.environ.items() if not key.startswith("PAPERSTRUCT_")}
    env.update({"PAPERSTRUCT_DATA_DIR": str(Path("/tmp") / "paperstruct-mcp-import-test")})
    completed = subprocess.run(
        [sys.executable, "-c", "import paperstruct.mcp_server"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
        cwd=str(ROOT),
    )
    assert completed.stdout == ""
    assert completed.stderr == ""
