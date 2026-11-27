from pathlib import Path

import pytest

from rwkv_ssd.backends.albatross import resolve_albatross_variant
from rwkv_ssd.runtime.errors import BackendNotAvailableError


@pytest.mark.parametrize("requested", [None, "faster3a_2607"])
def test_stock_albatross_reports_adapter_gap(tmp_path: Path, monkeypatch, requested):
    monkeypatch.delenv("ALBATROSS_VARIANT", raising=False)
    runner = tmp_path / "faster3a_2607" / "rwkv7_fast_v3a.py"
    runner.parent.mkdir()
    runner.touch()

    with pytest.raises(BackendNotAvailableError, match="resident CUDA runner.*layer-wise SSD adapter"):
        resolve_albatross_variant(tmp_path, requested)


def test_stock_albatross_does_not_shadow_existing_adapter(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("ALBATROSS_VARIANT", raising=False)
    runner = tmp_path / "faster3a_2607" / "rwkv7_fast_v3a.py"
    runner.parent.mkdir()
    runner.touch()
    (tmp_path / "faster3a_2605.py").touch()

    assert resolve_albatross_variant(tmp_path) == "faster3a_2605"
    (runner.parent / "__init__.py").touch()
    assert resolve_albatross_variant(tmp_path) == "faster3a_2607"


def test_explicit_dotted_adapter_module_can_be_a_nested_file(tmp_path: Path):
    package = tmp_path / "faster3a_2607"
    package.mkdir()
    (package / "ssd_adapter.py").touch()

    assert resolve_albatross_variant(tmp_path, "faster3a_2607.ssd_adapter") == "faster3a_2607.ssd_adapter"
