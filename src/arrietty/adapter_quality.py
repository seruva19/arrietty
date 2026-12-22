from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable


# SongEcho saves in its release's own layout - FiLM processors and melody encoder as two files - so a trained
# adapter can be handed to upstream's pipeline unchanged; both files are adapter weights and are checked.
ADAPTER_NAMES = (
    "adapter_model.safetensors",
    "adapter.safetensors",
    "lora.pt",
    "adapter.pt",
    "adapters.safetensors",
    "melody_encoder.safetensors",
    "songformer-heads.safetensors",
)


def discover_adapters(root: Path) -> list[Path]:
    files = [path for name in ADAPTER_NAMES for path in root.rglob(name)]
    files.extend(root.rglob("*.ckpt"))
    return sorted({path.resolve() for path in files if path.is_file()})


def _tensor_stats(tensors: Iterable[Any]) -> tuple[int, int, int, bool]:
    count = parameters = nonzero = 0
    finite = True
    for tensor in tensors:
        if not hasattr(tensor, "numel"):
            continue
        count += 1
        parameters += int(tensor.numel())
        nonzero += int(tensor.count_nonzero().item())
        if hasattr(tensor, "is_floating_point") and tensor.is_floating_point():
            finite = finite and bool(tensor.isfinite().all().item())
    return count, parameters, nonzero, finite


def _nested_tensors(value: Any) -> Iterable[Any]:
    if hasattr(value, "numel"):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _nested_tensors(item)


def inspect_adapter(
    path: str | Path,
    *,
    minimum_bytes: int = 1024,
    require_tensors: bool = True,
    require_nonzero: bool = True,
    require_finite: bool = True,
) -> dict[str, Any]:
    source = Path(path)
    if source.suffix == ".safetensors":
        from safetensors import safe_open

        with safe_open(source, framework="pt", device="cpu") as handle:
            names = list(handle.keys())
            stats = _tensor_stats(handle.get_tensor(name) for name in names)
    else:
        import torch

        payload = torch.load(source, map_location="cpu", weights_only=True)
        names = list(payload) if isinstance(payload, dict) else []
        stats = _tensor_stats(_nested_tensors(payload))
    count, parameters, nonzero, finite = stats
    issues = []
    if source.stat().st_size < minimum_bytes:
        issues.append("adapter file is unexpectedly small")
    if require_tensors and (count == 0 or parameters == 0):
        issues.append("adapter contains no tensors")
    if require_nonzero and nonzero == 0:
        issues.append("all adapter tensors are zero")
    if require_finite and not finite:
        issues.append("adapter contains non-finite values")
    return {
        "path": str(source.resolve()), "ok": not issues, "issues": issues,
        "bytes": source.stat().st_size, "tensor_count": count,
        "parameters": parameters, "nonzero_parameters": nonzero,
        "top_level_keys": names[:20],
    }


def inspect_adapter_tree(
    root: str | Path,
    *,
    minimum_bytes: int = 1024,
    require_tensors: bool = True,
    require_nonzero: bool = True,
    require_finite: bool = True,
) -> dict[str, Any]:
    source = Path(root)
    final_dir = source / "final_adapter"
    if source.is_file():
        files = [source.resolve()]
    else:
        files = discover_adapters(final_dir) if final_dir.is_dir() else discover_adapters(source)
    reports = [
        inspect_adapter(
            path,
            minimum_bytes=minimum_bytes,
            require_tensors=require_tensors,
            require_nonzero=require_nonzero,
            require_finite=require_finite,
        )
        for path in files
    ]
    return {"root": str(source.resolve()), "ok": bool(reports) and all(item["ok"] for item in reports), "adapters": reports}
