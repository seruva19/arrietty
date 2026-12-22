from __future__ import annotations

from arrietty.transformers_compat import Adafactor, get_scheduler


def test_optimizer_and_scheduler_imports_are_available() -> None:
    assert Adafactor.__name__ == "Adafactor"
    assert callable(get_scheduler)
