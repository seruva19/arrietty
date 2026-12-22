"""Compose LoRA factors without loading vendor code or a base checkpoint."""

from __future__ import annotations

import json
import math
import re
from dataclasses import replace
from pathlib import Path
from shutil import copyfile
from uuid import uuid4

from arrietty.config_base import ConfigError


def adapter_payload_path(path, *, vendor=False):
    """Keep placeholders and multi-file bundles intact until a payload is identifiable."""
    path = Path(path).expanduser().resolve()
    if not path.is_dir():
        return path
    preferred = path / "adapter_model.safetensors"
    legacy = path / "lora.pt"
    if preferred.is_file():
        return preferred.resolve()
    if not vendor and legacy.is_file():
        return legacy.resolve()
    files = [file for file in path.glob("*.safetensors") if file.is_file()]
    if len(files) == 1:
        return files[0].resolve()
    if not files and legacy.is_file():
        return legacy.resolve()
    return path


def _adapter_file(path):
    payload = adapter_payload_path(path, vendor=True)
    if payload.is_dir() or (Path(path).is_dir() and payload.suffix != ".safetensors"):
        raise ConfigError(f"Select one adapter file in {path}")
    return payload


def _matches_filter(name, pattern):
    # Stable Audio uses substrings with optional inclusive numeric ranges.
    parts = re.split(r"\[(\d+)-(\d+)\]", pattern.strip())
    if len(parts) == 1:
        return parts[0] in name
    bounds = [(int(a), int(b)) for a, b in zip(parts[1::3], parts[2::3])]
    expression = r"(\d+)".join(map(re.escape, parts[::3]))
    return any(all(min(a, b) <= int(n) <= max(a, b) for n, (a, b) in zip(match.groups(), bounds))
               for match in re.finditer(expression, name))


def _validate_targets(modules, options, ace):
    from arrietty.training.multilora import declared_names, validate_target_families

    names = {key.removeprefix("base_model.model.") if ace else key.removesuffix(".parametrizations.weight.0")
             for key in modules}
    if "matched_modules" in options and declared_names(options["matched_modules"]) != names:
        raise ConfigError("Vendor adapter differs from declared targets")
    if "target_modules" in options:
        targets = options["target_modules"]
        if ace and isinstance(targets, str):
            try:
                if targets.lower() != "all-linear" and not all(re.fullmatch(targets, name) for name in names):
                    raise ConfigError("Vendor adapter differs from declared targets")
            except re.error as exc:
                raise ConfigError("Invalid PEFT declared targets pattern") from exc
        else:
            validate_target_families(names, targets)
    if not ace and options.get("include") is not None:
        filters = declared_names(options["include"])
        matched = {pattern: {name for name in names if _matches_filter(name, pattern)} for pattern in filters}
        if not all(matched.values()) or set().union(*matched.values()) != names:
            raise ConfigError("Stable Audio adapter differs from declared targets")


def _read(path, ace):
    from safetensors import safe_open

    path = _adapter_file(path)
    with safe_open(str(path), framework="pt", device="cpu") as source:
        metadata = source.metadata() or {}
        state = {key: source.get_tensor(key) for key in source.keys()}
    options = json.loads(metadata.get("lora_config", "{}"))
    sidecar = path.parent / "adapter_config.json"
    if ace and sidecar.is_file():
        options = json.loads(sidecar.read_text(encoding="utf-8"))
    if (options.get("adapter_type", "lora") != "lora" or options.get("use_dora")
            or options.get("rank_pattern") or options.get("alpha_pattern")):
        raise ConfigError("Host merging requires ordinary LoRA factors with a global scale")
    down, up = (".lora_A.weight", ".lora_B.weight") if ace else (".lora_A", ".lora_B")
    modules = {}
    for key in state:
        if key.endswith(down):
            name = key.removesuffix(down)
            a, b = state[key], state.get(name + up)
            if (b is None or a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]
                    or not a.isfinite().all() or not b.isfinite().all()):
                raise ConfigError(f"Invalid LoRA factors for {name}")
            rank = a.shape[0]
            alpha = options.get("lora_alpha" if ace else "alpha", rank)
            scale = alpha / (math.sqrt(rank) if options.get("use_rslora") else rank)
            if not math.isfinite(scale):
                raise ConfigError("Invalid LoRA scaling")
            modules[name] = (a.float(), b.float(), scale)
    if not modules or len(modules) * 2 != len(state):
        raise ConfigError(f"Expected complete vendor LoRA factor pairs in {path}")
    _validate_targets(modules, options, ace)
    return modules, options


def _compose(entries, method):
    import torch
    from arrietty.training.multilora import merge_multiple_adapters

    if method == "linear":
        # Exact low-rank sum. Avoid dense square matrices on large diffusion models.
        return torch.cat([a for a, _, _ in entries]), torch.cat([b * w for _, b, w in entries], 1)
    delta = merge_multiple_adapters([b @ a for a, b, _ in entries], [w for _, _, w in entries], method=method)
    rows, cols = delta.shape
    identity = torch.eye(min(rows, cols))
    return (identity, delta) if rows >= cols else (delta, identity)


def vendor_stack(config, run_dir):
    """Return a run-local PEFT directory or Stable Audio parametrization checkpoint."""
    stack = getattr(config, "multilora_stack", None)
    if not stack or not stack.multilora_slots:
        return config
    import torch
    from safetensors.torch import save_file

    ace = config.trainer.backend == "acestep"
    controller = stack.controller()
    controller.validate_export({})
    selected = [(s.adapter_path, s.dit_scale, s.lm_scale) for s in controller.slots]
    primary = config.eval.adapter_path
    seen = set()
    for path, _, _ in selected:
        payload = adapter_payload_path(path, vendor=True)
        if payload in seen:
            raise ConfigError("Vendor Multi-LoRA slot overlaps another slot")
        seen.add(payload)
    if primary:
        if adapter_payload_path(primary, vendor=True) in seen:
            raise ConfigError("Primary vendor adapter overlaps a Multi-LoRA slot")
        selected.insert(0, (primary, 1.0, 1.0))
    groups = {}
    settings = None
    for path, dit, lm in selected:
        modules, options = _read(path, ace)
        if settings is None:
            settings = options
        elif modules.keys() != groups.keys():
            raise ConfigError("Merge vendor adapters with matching projection sets")
        for key, (a, b, scale) in modules.items():
            value = lm if key.startswith("conditioner.") else dit
            groups.setdefault(key, []).append((a, b, scale * value))
    merged = {key: _compose(entries, controller.method) for key, entries in groups.items()}
    rank = max(a.shape[0] for a, _ in merged.values())
    state = {}
    for key, (a, b) in merged.items():
        padding = rank - len(a)
        suffix = ".weight" if ace else ""
        state[key + ".lora_A" + suffix] = torch.nn.functional.pad(a, (0, 0, 0, padding))
        state[key + ".lora_B" + suffix] = torch.nn.functional.pad(b, (0, padding))
    directory = Path(run_dir) / "merged_adapters" / uuid4().hex
    directory.mkdir(parents=True)
    file = directory / "adapter_model.safetensors"
    if ace:
        settings.update(r=rank, lora_alpha=rank, use_rslora=False, peft_type="LORA", inference_mode=True)
        settings.setdefault("target_modules", sorted({k.split(".")[-1] for k in merged}))
        (directory / "adapter_config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    else:
        settings.update(rank=rank, alpha=rank, adapter_type="lora", use_rslora=False)
    save_file(state, str(file), metadata={"lora_config": json.dumps(settings), "format": "pt"})
    export = stack.multilora_export_path
    if export:
        export.parent.mkdir(parents=True, exist_ok=True)
        if export.exists():
            raise ConfigError(f"Refusing to overwrite an existing adapter: {export}")
        copyfile(file, export)
    return replace(config, eval=replace(config.eval, adapter_path=directory if ace else file), multilora_stack=None)
