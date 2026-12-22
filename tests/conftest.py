from __future__ import annotations

import os
from collections.abc import Generator
from pathlib import Path

import pytest

from paperstruct.config import Settings

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def isolate_settings(monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    for key in list(os.environ):
        if key.startswith("PAPERSTRUCT_"):
            monkeypatch.delenv(key, raising=False)
    yield


@pytest.fixture
def fixtures() -> Path:
    return FIXTURES


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        page_batch_size=2,
        ollama_url="http://127.0.0.1:9",  # unreachable, for graceful-degradation tests
    )
