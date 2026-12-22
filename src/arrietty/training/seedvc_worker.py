"""Isolated subprocess worker for GPL-3.0 Seed-VC training and conversion.

Core Arrietty invokes this module inside a separate Python process
(`python -m arrietty.training.seedvc_worker`) so vendored GPL-3.0
`vendor/SeedVC` modules are never imported into the core Arrietty process.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

EVENT_PREFIX = "__ARRIETTY_SEEDVC_EVENT__:"
METRIC_PREFIX = "__ARRIETTY_SEEDVC_METRIC__:"


def _emit_event(level: str, stage: str, message: str, payload: dict[str, Any] | None = None) -> None:
    print(
        EVENT_PREFIX + json.dumps({"level": level, "stage": stage, "message": message, "payload": payload}),
        flush=True,
    )


def _emit_metric(step: int, total: int, metrics: dict[str, Any]) -> None:
    print(
        METRIC_PREFIX + json.dumps({"step": step, "total": total, "metrics": metrics}),
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    if __name__ != "__main__":
        raise RuntimeError(
            "arrietty.training.seedvc_worker must run as an isolated subprocess "
            "(`python -m arrietty.training.seedvc_worker`), never in-process."
        )
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 3 or args[0] not in {"train", "generate"}:
        raise SystemExit("Usage: python -m arrietty.training.seedvc_worker <train|generate> <config.yaml> <run_dir>")
    mode, config_path, run_dir = args[0], Path(args[1]), Path(args[2])
    from arrietty.configs.io import load_run_config
    from arrietty.training.seedvc import _generate_seedvc_inprocess, _train_seedvc_lora_inprocess
    from arrietty.training.seedvc_loader import enable_seedvc_worker_inprocess

    enable_seedvc_worker_inprocess()
    config = load_run_config(config_path)
    if mode == "train":
        _train_seedvc_lora_inprocess(config, run_dir=run_dir, log_event=_emit_event, update_metrics=_emit_metric)
    else:
        _generate_seedvc_inprocess(config, run_dir=run_dir, log_event=_emit_event, update_metrics=_emit_metric)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
