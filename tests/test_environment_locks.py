from __future__ import annotations

from pathlib import Path

from arrietty.model_backends.registry import iter_backend_modules
from scripts.bootstrap_backend_env import PROFILES


def test_historical_backend_locks_are_portable_provenance() -> None:
    root = Path(__file__).resolve().parent.parent / "environments"
    locks = [path for path in root.glob("*.txt") if path.name != "muse-decoder.txt"]
    assert locks
    for lock in locks:
        requirements = [line for line in lock.read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")]
        # Each profile pins a versioned direct runtime stack.
        assert len(requirements) >= 8
        assert all("==" in line or line.startswith(("--", "-f ")) for line in requirements)
        assert any(line.startswith("torch==") for line in requirements)
        assert not any("/mnt/" in line or "-e " in line for line in requirements)


def test_muse_decoder_has_a_separate_pinned_lock() -> None:
    lock = Path(__file__).resolve().parent.parent / "environments" / "muse-decoder.txt"
    requirements = lock.read_text(encoding="utf-8").splitlines()
    assert any(line.startswith("fairseq==0.12.2") for line in requirements)
    assert any(line.startswith("omegaconf==2.0.6") for line in requirements)


def test_historical_bootstrap_profiles_reference_registered_backends() -> None:
    registered = {module.BACKEND for module in iter_backend_modules()}
    # Backend profiles use these locks; other backends use the shared requirements.txt.
    assert (PROFILES - {"muse-decoder", "shao"}) <= registered
    assert "shao" in PROFILES


def test_every_historical_lock_is_selectable_by_bootstrap() -> None:
    root = Path(__file__).resolve().parent.parent / "environments"
    assert PROFILES == {path.stem for path in root.glob("*.txt")}
    assert {"lada_band", "musicon_gen", "vidmuse"} <= PROFILES
