from __future__ import annotations

import subprocess
import time
from typing import Any


def apply_telemetry_smoothing(managed: Any, snapshot: dict[str, Any]) -> dict[str, Any]:
    """Attach ma5_loss, ema_loss, epoch/max_epochs, grad_norm and vram_alert without altering ManagedRun init."""
    out = dict(snapshot)
    latest = getattr(getattr(managed, "record", None), "latest_metrics", None) or {}
    for key in ("epoch", "max_epochs", "grad_norm"):
        if key not in out and key in latest:
            out[key] = latest[key]
    raw_loss = out.get("loss")
    if isinstance(raw_loss, (int, float)) and not isinstance(raw_loss, bool):
        loss_val = float(raw_loss)
        if loss_val == loss_val and abs(loss_val) != float("inf"):
            history = getattr(managed, "_loss_window", None)
            if history is None:
                history = []
                try:
                    managed._loss_window = history
                except (AttributeError, TypeError):
                    pass
            history.append(loss_val)
            if len(history) > 5:
                del history[:-5]
            out["ma5_loss"] = round(sum(history) / len(history), 6)
            prev_ema = getattr(managed, "_ema_loss", None)
            ema_val = loss_val if prev_ema is None else (0.2 * loss_val + 0.8 * float(prev_ema))
            try:
                managed._ema_loss = ema_val
            except (AttributeError, TypeError):
                pass
            out["ema_loss"] = round(ema_val, 6)
    vram_used = next(
        (out[k] for k in ("vram_allocated_mb", "vram_reserved_mb", "vram_process_mb") if out.get(k) is not None),
        None,
    )
    vram_total = out.get("vram_total_mb")
    if isinstance(vram_used, (int, float)) and not isinstance(vram_used, bool):
        if isinstance(vram_total, (int, float)) and vram_total > 0:
            ratio = float(vram_used) / float(vram_total)
            out["vram_alert"] = 1 if ratio >= 0.90 else 0
        else:
            out["vram_alert"] = 1 if float(vram_used) >= 22528.0 else 0
    return out


def runtime_metric_snapshot(
    managed: Any,
    *,
    current_step: int,
    total_steps: int,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    snapshot = dict(metrics)
    elapsed = max(time.monotonic() - float(managed.started_monotonic), 0.001)
    snapshot["elapsed_seconds"] = round(elapsed, 3)
    if current_step > 0:
        speed = current_step / elapsed
        snapshot["steps_per_second"] = round(speed, 4)
        if total_steps > current_step and speed > 0:
            snapshot["eta_seconds"] = round((total_steps - current_step) / speed, 2)
    rss_mb = _resident_memory_mb()
    if rss_mb is not None:
        snapshot["ram_rss_mb"] = round(rss_mb, 1)
    snapshot.update(_cuda_memory_metrics(managed))
    return apply_telemetry_smoothing(managed, snapshot)


def _resident_memory_mb() -> float | None:
    try:
        import resource

        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    except (ImportError, OSError, ValueError):
        return None


def _cuda_memory_metrics(managed: Any) -> dict[str, float]:
    try:
        import torch

        if torch.cuda.is_available():
            divisor = 1024.0 * 1024.0
            allocated = float(torch.cuda.memory_allocated()) / divisor
            reserved = float(torch.cuda.memory_reserved()) / divisor
            peak = float(torch.cuda.max_memory_allocated()) / divisor
            if allocated or reserved or peak:
                metrics = {
                    "vram_allocated_mb": round(allocated, 1),
                    "vram_reserved_mb": round(reserved, 1),
                    "vram_peak_mb": round(peak, 1),
                }
                try:
                    total = float(torch.cuda.get_device_properties(0).total_memory) / divisor
                    if total > 0:
                        metrics["vram_total_mb"] = round(total, 1)
                except (RuntimeError, AttributeError):
                    pass
                return metrics
    except (ImportError, RuntimeError):
        pass
    process = getattr(managed, "process", None)
    used = _nvidia_process_memory_mb(process.pid if process is not None else None)
    return {"vram_process_mb": used} if used is not None else {}


def _nvidia_process_memory_mb(pid: int | None) -> float | None:
    if pid is None:
        return None
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=1.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 2 and parts[0] == str(pid):
            try:
                return round(float(parts[1]), 1)
            except ValueError:
                return None
    return None
