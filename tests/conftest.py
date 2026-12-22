from __future__ import annotations

from pathlib import Path

import pytest

from paperstruct.config import Settings

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixtures() -> Path:
    return FIXTURES


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        page_batch_size=2,
        ollama_url="http://127.0.0.1:9",  # unreachable, for graceful-degradation tests
    )
