from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixtures() -> Path:
    return FIXTURES


@pytest.fixture(autouse=True)
def isolated_data_dir(tmp_path, monkeypatch):
    """Keep tests from touching the real data/ directory."""
    monkeypatch.setenv("ANNOTAGENT_DATA_DIR", str(tmp_path / "data"))
