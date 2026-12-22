from __future__ import annotations

import json
import codecs
import re
import subprocess
import threading
from pathlib import Path
from typing import Any, Mapping

from arrietty.acestep_runner import build_subprocess_env
from arrietty.training.events import RunEvent, utc_now_iso
from arrietty.training.runtime_metrics import runtime_metric_snapshot
from arrietty.training.runtime_state import ManagedRun
from arrietty.training.run_logs import append_run_log


STEP_RE = re.compile(r"Step (?P<step>\d+), Loss: (?P<loss>[0-9.]+)")
EPOCH_RE = re.compile(r"Epoch (?P<epoch>\d+)/(?P<max_epochs>\d+)")
GRAD_NORM_RE = re.compile(r"grad[_ ]norm[:=]\s*(?P<grad_norm>[0-9.eE+-]+)", re.IGNORECASE)
PREPROCESS_OK_RE = re.compile(r"Pass (?P<pass_no>[12]) OK:")
SHARD_RE = re.compile(
    r"Loading checkpoint shards:\s+(?P<pct>\d+)%\|.*?\|\s+(?P<done>\d+)/(?P<total>\d+)"
)


def update_run_metrics(managed: ManagedRun, *, current_step: int, total_steps: int, metrics: dict[str, Any]) -> None:
    managed.record.current_step = current_step
    managed.record.total_steps = total_steps
    visible = _visible_metrics(
        managed,
        runtime_metric_snapshot(
            managed,
            current_step=current_step,
            total_steps=total_steps,
            metrics=metrics,
        ),
    )
    managed.record.latest_metrics.update(visible)
    should_emit = (
        current_step != managed.last_metric_step
        and (
            current_step <= 1
            or (total_steps > 0 and current_step >= total_steps)
            or current_step % managed.metric_emit_every == 0
        )
    )
    if should_emit:
        managed.last_metric_step = current_step
        emit_run_event(
            managed,
            level="info",
            kind="metric",
            message=f"Step {current_step}/{total_steps or '?'}",
            payload=visible,
        )


def _visible_metrics(managed: ManagedRun, metrics: Mapping[str, Any]) -> dict[str, Any]:
    if managed.capture_system_stats:
        return dict(metrics)
    system_tokens = (
        "vram",
        "gpu",
        "memory",
        "throughput",
        "elapsed",
        "eta",
        "rss",
        "steps_per_second",
    )
    return {
        key: value
        for key, value in metrics.items()
        if not any(token in str(key).lower() for token in system_tokens)
    }


def _should_emit(managed: ManagedRun, *, level: str, kind: str) -> bool:
    if kind in {"lifecycle", "failure", "control", "log_scope"}:
        return True
    ranks = {"debug": 10, "info": 20, "success": 20, "warning": 30, "error": 40}
    threshold = ranks.get(managed.log_level, ranks["info"])
    return ranks.get(level, ranks["info"]) >= threshold


def run_subprocess(
    managed: ManagedRun,
    command: list[str],
    *,
    cwd: Path,
    env_root: Path | None = None,
    extra_env: Mapping[str, str] | None = None,
) -> None:
    # env_root anchors PYTHONPATH/HF caches at the vendor repo even when cwd is moved
    # elsewhere (e.g. ACE-Step's path-safety roots to cwd, so cwd must contain the data).
    env = build_subprocess_env(env_root if env_root is not None else cwd)
    if extra_env:
        env.update(extra_env)
    process = subprocess.Popen(
        command,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    managed.process = process
    fatal_output: list[str] = []
    reader_errors: list[BaseException] = []

    def drain(pipe, stream: str) -> None:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        pending = ""
        failed = False

        def line(value: str) -> None:
            cleaned = value.rstrip()
            with managed.condition:
                consume_log_line(managed, cleaned)
                if is_fatal_log_line(cleaned):
                    fatal_output[:] = [cleaned]

        try:
            while True:
                data = pipe.buffer.read1(4096)
                text = decoder.decode(data, final=not data)
                if text:
                    if not failed:
                        try:
                            append_run_log(managed, stream, text)
                            pending += text
                            while "\n" in pending or len(pending) > 8192:
                                end = pending.find("\n")
                                end = min(end + 1, 8192) if end >= 0 else 8192
                                line(pending[:end])
                                pending = pending[end:]
                        except BaseException as exc:
                            reader_errors.append(exc)
                            failed = True
                if not data:
                    break
            if pending and not failed:
                line(pending)
        except BaseException as exc:
            reader_errors.append(exc)
        finally:
            pipe.close()

    assert process.stdout is not None and process.stderr is not None
    readers = [threading.Thread(target=drain, args=(process.stdout, "stdout"), daemon=True),
               threading.Thread(target=drain, args=(process.stderr, "stderr"), daemon=True)]
    for reader in readers:
        reader.start()
    try:
        while True:
            if managed.stop_event.is_set() and process.poll() is None:
                process.terminate()
            try:
                return_code = process.wait(timeout=0.1)
                break
            except subprocess.TimeoutExpired:
                continue
        for reader in readers:
            reader.join()
    finally:
        managed.process = None

    if managed.stop_event.is_set():
        managed.record.status = "cancelled"
        managed.record.stage = "cancelled"
        emit_run_event(managed, level="warning", kind="lifecycle", message="Run cancelled.")
        return
    if reader_errors:
        raise RuntimeError("Could not capture subprocess output") from reader_errors[0]
    if return_code != 0:
        raise RuntimeError(f"Command exited with code {return_code}: {' '.join(command)}")
    if fatal_output:
        raise RuntimeError(f"Command reported a fatal error despite exit code 0: {fatal_output[-1]}")


def is_fatal_log_line(line: str) -> bool:
    lowered = line.lower()
    return "training failed --" in lowered or "[fail] training failed:" in lowered


def consume_log_line(managed: ManagedRun, line: str) -> None:
    step_match = STEP_RE.search(line)
    epoch_match = EPOCH_RE.search(line)
    preprocess_match = PREPROCESS_OK_RE.search(line)
    shard_match = SHARD_RE.search(line)
    if step_match:
        step = int(step_match.group("step"))
        step_metrics: dict[str, Any] = {"loss": float(step_match.group("loss"))}
        gn_match = GRAD_NORM_RE.search(line)
        if gn_match:
            try:
                step_metrics["grad_norm"] = float(gn_match.group("grad_norm"))
            except ValueError:
                pass
        update_run_metrics(
            managed,
            current_step=step,
            total_steps=max(managed.record.total_steps, step),
            metrics=step_metrics,
        )
    else:
        gn_match = GRAD_NORM_RE.search(line)
        if gn_match:
            try:
                managed.record.latest_metrics["grad_norm"] = float(gn_match.group("grad_norm"))
            except ValueError:
                pass
    if epoch_match:
        epoch = int(epoch_match.group("epoch"))
        max_epochs = int(epoch_match.group("max_epochs"))
        managed.record.latest_metrics["epoch"] = epoch
        managed.record.latest_metrics["max_epochs"] = max_epochs
        steps_per_epoch = int(managed.record.latest_metrics.get("steps_per_epoch", 0) or 0)
        if steps_per_epoch > 0:
            managed.record.total_steps = max(steps_per_epoch * max_epochs, managed.record.current_step)
        elif managed.record.current_step > 0 and epoch > 0:
            managed.record.total_steps = max(
                round(managed.record.current_step * (max_epochs / epoch)),
                managed.record.current_step,
            )
        elif managed.record.total_steps <= 0:
            managed.record.total_steps = max_epochs
    if preprocess_match:
        pass_no = int(preprocess_match.group("pass_no"))
        total = int(managed.record.latest_metrics.get("samples", 0))
        key = f"preprocess_pass_{pass_no}"
        managed.record.latest_metrics[key] = int(managed.record.latest_metrics.get(key, 0)) + 1
        if total:
            managed.record.latest_metrics[f"preprocess_pass_{pass_no}_total"] = total
    if shard_match:
        managed.record.latest_metrics["shard_percent"] = int(shard_match.group("pct"))
        managed.record.latest_metrics["shard_done"] = int(shard_match.group("done"))
        managed.record.latest_metrics["shard_total"] = int(shard_match.group("total"))
    kind = classify_log_line(line)
    level = "info" if kind != "error" else "error"
    count = managed.classified_log_events.get(kind, 0)
    if count < 1024 and _should_emit(managed, level=level, kind=kind):
        emit_run_event(managed, level=level, kind=kind, message=line)
        managed.classified_log_events[kind] = count + 1


def classify_log_line(line: str) -> str:
    lowered = line.lower()
    if "checkpoint saved" in lowered or "checkpoint saved at epoch" in lowered:
        return "checkpoint"
    if "training complete" in lowered:
        return "complete"
    if "pass 1" in lowered or "pass 2" in lowered:
        return "preprocess"
    # A successful preprocessing summary may report zero failed inputs.
    severity_text = re.sub(r"\b0\s+(?:failed|failures?|errors?)\b", "", lowered)
    if "fail" in severity_text or "error" in severity_text:
        return "error"
    return "log"


def emit_run_event(
    managed: ManagedRun,
    *,
    level: str,
    kind: str,
    message: str,
    payload: dict[str, Any] | None = None,
) -> None:
    if not _should_emit(managed, level=level, kind=kind):
        return
    visible_payload = _visible_metrics(managed, payload or {})
    with managed.condition:
        event = RunEvent(
            index=len(managed.events),
            timestamp=utc_now_iso(),
            level=level,
            kind=kind,
            message=message,
            payload=visible_payload,
        )
        managed.events.append(event)
        append_jsonl(managed.record.output_dir / "events.jsonl", event.to_dict())
        managed.condition.notify_all()


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def write_json(path: Path, payload: dict[str, Any] | list[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload))
        handle.write("\n")


def save_audio_tensor(
    path: Path | str,
    waveform: Any,
    sample_rate: int,
    *,
    subtype: str | None = None,
) -> Path:
    """Write an audio tensor/array to WAV/FLAC via soundfile without requiring torchcodec.

    Accepts ``(T,)`` or ``(C, T)`` tensors/arrays (matching ``torchaudio.save`` conventions)
    and falls back to ``torchaudio.save`` only for formats unsupported by ``soundfile``.
    """
    import numpy as np

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    data = waveform
    if hasattr(data, "detach"):
        data = data.detach()
    if hasattr(data, "cpu"):
        data = data.cpu()
    if hasattr(data, "dtype") and str(data.dtype) in {"torch.bfloat16", "torch.float16"}:
        data = data.float()
    arr = np.asarray(data)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim == 2 and arr.shape[0] <= 16 and arr.shape[0] <= arr.shape[1]:
        arr = arr.T
    if arr.dtype.kind == "f" and arr.dtype != np.float32:
        arr = arr.astype(np.float32, copy=False)
    try:
        import soundfile as sf

        kwargs: dict[str, Any] = {}
        if subtype is not None:
            kwargs["subtype"] = subtype
        sf.write(str(target), arr, int(sample_rate), **kwargs)
        return target
    except Exception:
        import torchaudio

        torchaudio.save(str(target), waveform, int(sample_rate))
        return target
