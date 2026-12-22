"""Public source-boundary contracts for the TANGO integrations."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError
from arrietty.vendor_assets import (
    USER_PROVISIONED_VENDOR_DIRS,
    VENDOR_SOURCES,
    bundled_vendor_source,
    verify_vendor_source,
)


PIN = "34ecd38898508017ca937508a047b42817d2b070"


def _config(backend: str, vendor_repo: Path):
    return SimpleNamespace(
        trainer=SimpleNamespace(
            backend=backend,
            vendor_repo=vendor_repo,
            asset_offline_mode=False,
        )
    )


@pytest.mark.parametrize("backend", ["tango", "tango2"])
def test_tango_source_is_pinned_and_user_provisioned(backend: str) -> None:
    source = VENDOR_SOURCES[backend]

    assert source.repository == "https://github.com/declare-lab/tango.git"
    assert source.revision == PIN
    assert USER_PROVISIONED_VENDOR_DIRS[backend] == "Tango"
    assert bundled_vendor_source(backend) is None


@pytest.mark.parametrize("backend", ["tango", "tango2"])
def test_missing_tango_source_names_installed_provision_command(
    backend: str, tmp_path: Path
) -> None:
    target = tmp_path / "vendor" / "Tango"

    with pytest.raises(
        ConfigError,
        match=rf"arrietty vendors fetch --backend {backend} --root ./vendor",
    ):
        verify_vendor_source(_config(backend, target))


def test_tango_runtime_patches_do_not_mutate_the_checkout() -> None:
    source = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "arrietty"
        / "training"
        / "tango_patches.py"
    ).read_text(encoding="utf-8")

    forbidden = ("write_text(", "write_bytes(", "unlink(", "rename(", "replace(")
    assert not any(token in source for token in forbidden)
