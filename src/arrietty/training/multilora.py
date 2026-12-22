"""Flow solvers and composable native adapter deltas."""

import math
import json
import re
from contextlib import contextmanager
from pathlib import Path

import torch
from torch.nn import functional as F

from arrietty.configs.music_policies import (
    MAX_MULTILORA_SLOTS as MAX_MULTILORA_SLOTS,
    MultiLoraSlot as MultiLoraSlot,
)
from arrietty.config_base import ConfigError


def flow_schedule(steps, shift=1.0, device=None):
    if steps < 1 or not math.isfinite(shift) or shift <= 0:
        raise ConfigError("Invalid flow steps or shift")
    t = torch.linspace(1, 0, steps + 1, device=device, dtype=torch.float64)
    return shift * t / (1 + (shift - 1) * t)


def projected_guidance(cond, delta, previous=None, *, momentum=-0.5, threshold=2.5, eta=0.0):
    direction = delta.float() if previous is None else delta.float() + momentum * previous
    dims = tuple(range(1, direction.ndim)) if direction.ndim > 1 else (0,)
    clipped = direction
    if threshold:
        norm = torch.linalg.vector_norm(direction, dim=dims, keepdim=True)
        clipped = direction * (threshold / norm.clamp_min(threshold))
    axis = F.normalize(cond.float(), dim=dims, eps=1e-8)
    parallel = (clipped * axis).sum(dims, keepdim=True) * axis
    return clipped + (eta - 1) * parallel, direction


def _adams_bashforth(history, start, end):
    # Integrate the Lagrange basis on the shifted (nonuniform) grid.
    update = 0
    for i, (t, v) in enumerate(history):
        rest = [u for j, (u, _) in enumerate(history) if j != i]
        h = end - start
        if not rest:
            weight = h
        elif len(rest) == 1:
            weight = h * ((start + end) / 2 - rest[0]) / (t - rest[0])
        else:
            a, b = rest
            weight = h * ((start-a)*(start-b) + h*(2*start-a-b)/2 + h*h/3) / ((t-a)*(t-b))
        update = update + weight * v
    return update


@torch.no_grad()
def sample_dit_flow(velocity, initial, *, steps=15, solver="ab3", sampler_flow_shift=1.0,
                    unconditional=None, cfg_scale=1.0, apg_enabled=False, apg_momentum=-0.5,
                    apg_norm_threshold=2.5, apg_eta=0.0, guidance_interval_start=0.0,
                    guidance_interval_end=1.0, lora_skip_early_steps=0, controller=None, generator=None,
                    start_time=1.0, constraint=None, sde_window=None, ode_solver="euler", step_trace=None):
    """Integrate a batched velocity callback. All evaluations in one interval share adapter scales."""
    if cfg_scale != 1 and unconditional is None:
        raise ConfigError("Guidance requires an unconditional velocity")
    if solver == "mix_sde" and ode_solver not in ("euler", "midpoint"):
        raise ConfigError(f"MixSDE ode_solver must be 'euler' or 'midpoint', got {ode_solver!r}")
    times = flow_schedule(steps, sampler_flow_shift).tolist()
    if not 0 < start_time <= 1:
        raise ConfigError("Flow start_time must be in (0, 1]")
    times = [t * start_time for t in times]
    mix_start, mix_end = (0, max(1, steps - 1)) if sde_window is None else sde_window
    x = initial.float()
    history = []
    previous = old_data = old_lambda = None
    last_field = None
    for i, (t, u) in enumerate(zip(times, times[1:])):
        if controller is not None:
            controller.set_step(i, steps, skip=lora_skip_early_steps)
        active = cfg_scale != 1 and guidance_interval_start <= i / steps < guidance_interval_end

        field = (active, tuple(controller.scales("dit")) if controller is not None else ())
        if field != last_field:
            history.clear()
            previous = old_data = old_lambda = None
            last_field = field

        if constraint is not None:
            x = constraint(x, t)

        def evaluate(value, time):
            if constraint is not None and time != t:
                value = constraint(value, time)
            cond = velocity(value, time).float()
            if not active:
                return cond, None
            delta = cond - unconditional(value, time).float()
            state = None
            if apg_enabled:
                delta, state = projected_guidance(cond, delta, previous, momentum=apg_momentum,
                                                   threshold=apg_norm_threshold, eta=apg_eta)
            return cond + (cfg_scale - 1) * delta, state

        x_before = x
        v, state = evaluate(x, t)
        dt = u - t
        stochastic = False
        if solver == "euler":
            x = x + dt * v
        elif solver == "heun":
            second, _ = evaluate(x + dt * v, u)
            x = x + dt * (v + second) / 2
        elif solver == "midpoint":
            middle, _ = evaluate(x + dt * v / 2, t + dt / 2)
            x = x + dt * middle
        elif solver == "ab3":
            history = [(t, v), *history[:2]]
            if len(history) == 1:
                middle, _ = evaluate(x + dt * v / 2, t + dt / 2)
                x = x + dt * middle
            else:
                x = x + _adams_bashforth(history, t, u)
        elif solver == "dpmpp_2m":
            data = x - t * v
            lam = math.log((1 - t) / t) if t < 1 else None
            estimate = data
            if u and old_lambda is not None:
                ratio = (math.log((1 - u) / u) - lam) / (lam - old_lambda)
                estimate = data + ratio * (data - old_data) / 2
            x = (u / t) * x + (1 - u / t) * estimate
            old_data, old_lambda = data, lam
        elif solver == "sde":
            # Reverse flow SDE with diffusion sqrt(2t), using score = -(x + (1-t)v)/t.
            if u:
                x = x + dt * (v + x + (1 - t) * v)
                x = x + math.sqrt(-2 * t * dt) * torch.randn(x.shape, device=x.device, generator=generator)
                stochastic = True
            else:
                x = x - t * v
        elif solver == "mix_sde":
            # Hybrid MixGRPO rollout: stochastic SDE strictly inside [mix_start, mix_end), ODE outside.
            if mix_start <= i < mix_end and u:
                x = x + dt * (v + x + (1 - t) * v)
                x = x + math.sqrt(-2 * t * dt) * torch.randn(x.shape, device=x.device, generator=generator)
                stochastic = True
            elif ode_solver == "midpoint" and u:
                middle, _ = evaluate(x + dt * v / 2, t + dt / 2)
                x = x + dt * middle
            else:
                x = x + dt * v
        else:
            raise ConfigError(f"Unknown flow solver {solver}")
        if step_trace is not None:
            step_trace.append((x_before.detach(), t, v.detach(), x.detach(), dt, stochastic))
        previous = state
    return constraint(x, 0.0) if constraint is not None else x


def merge_multiple_adapters(
    deltas,
    scales=None,
    *,
    method="linear",
    density=0.5,
    drop_rate=0.5,
    seed=0,
    svd_rank_tol=1e-5,
    layer_name=None,
    measured_profile=None,
    eq_weights=None,
    layer_depth=None,
):
    """Merge effective delta tensors for one projection."""
    if not deltas or not 0 < density <= 1 or not 0 <= drop_rate < 1:
        raise ConfigError("Invalid adapter count, density or drop rate")
    weights = [1.0] * len(deltas) if scales is None else list(scales)
    if layer_name is not None and eq_weights is not None:
        from arrietty.training.peft_native import classify_layer_eq, infer_layer_depth, parse_block_eq_bands

        parsed_eq = parse_block_eq_bands(eq_weights)
        depth = int(layer_depth) if layer_depth is not None else max(1, infer_layer_depth([layer_name]))
        gain = float(classify_layer_eq(layer_name, depth, parsed_eq, measured_profile=measured_profile))
        weights = [float(w) * gain for w in weights]
    stack = torch.stack([x.float() * w for x, w in zip(deltas, weights, strict=True)])
    if method == "linear":
        return stack.sum(0)
    if method == "dare":
        rng = torch.Generator(device=stack.device).manual_seed(seed)
        keep = torch.rand(stack.shape, device=stack.device, generator=rng) >= drop_rate
        return (stack * keep).sum(0) / (1 - drop_rate)
    if method == "ties":
        flat = stack.flatten(1)
        k = max(1, round(density * flat.shape[1]))
        indices = flat.abs().topk(k, dim=1).indices
        trimmed = torch.zeros_like(flat).scatter_(1, indices, flat.gather(1, indices))
        agree = (trimmed.sign() == trimmed.sum(0).sign()) & (trimmed != 0)
        return ((trimmed * agree).sum(0) / agree.sum(0).clamp_min(1)).reshape_as(stack[0])
    if method == "slerp":
        result = stack[0]
        total = abs(weights[0])
        for item, weight in zip(stack[1:], weights[1:]):
            scale = abs(weight)
            if not scale:
                continue
            if not total:
                total, result = scale, item
                continue
            t = scale / (scale + total)
            a, b = result / total, item / scale
            cosine = F.cosine_similarity(a.flatten(), b.flatten(), dim=0).clamp(-1, 1)
            total += scale
            if cosine.abs() > 0.9995 or not a.norm() or not b.norm():
                result = result + item
            else:
                angle = cosine.acos()
                result = total * (((1-t)*angle).sin()*a + (t*angle).sin()*b) / angle.sin()
        return result
    if method == "svd_orthogonal":
        if stack.shape[0] == 1:
            return stack[0]
        eps_dtype = float(torch.finfo(stack.dtype).eps)
        if stack[0].ndim != 2:
            # 1D (bias) or general tensor: two-pass Gram-Schmidt orthogonal projection.
            merged = stack[0].clone()
            basis: list[torch.Tensor] = []
            n0 = float(merged.norm().item())
            if n0 > 1e-8:
                basis.append(merged.flatten() / n0)
            for item in stack[1:]:
                item_norm = float(item.norm().item())
                if item_norm <= 1e-8:
                    continue
                rel_tol = max(float(svd_rank_tol), 64.0 * eps_dtype) * item_norm
                vec = item.flatten()
                for _ in range(2):
                    for q in basis:
                        vec = vec - torch.dot(vec, q) * q
                nv = float(vec.norm().item())
                if nv <= max(1e-8, rel_tol):
                    continue
                merged = merged + vec.reshape_as(item)
                basis.append(vec / nv)
            return merged
        # 2D projection matrix: sequential left-subspace orthogonal complement via SVD
        # with two-pass reorthogonalization and relative numerical rank tolerance.
        merged = stack[0].clone()
        out_dim, in_dim = merged.shape
        dim_factor = float(max(out_dim, in_dim))
        q_basis: torch.Tensor | None = None
        n0 = float(merged.norm().item())
        if n0 > 1e-8:
            u0, s0, _ = torch.linalg.svd(merged, full_matrices=False)
            tol0 = max(float(svd_rank_tol), dim_factor * eps_dtype) * float(s0[0].item())
            keep0 = s0 > max(1e-8, tol0)
            if keep0.any():
                q_basis = u0[:, keep0]
        for item in stack[1:]:
            item_norm = float(item.norm().item())
            if item_norm <= 1e-8:
                continue
            item_smax = float(torch.linalg.svdvals(item)[0].item())
            rel_tol = max(1e-8, max(float(svd_rank_tol), dim_factor * eps_dtype) * max(item_smax, item_norm))
            if q_basis is None:
                ortho = item
            elif q_basis.shape[1] >= out_dim:
                # Full-rank left subspace: use Frobenius-orthogonal complement relative to merged.
                denom = float((merged * merged).sum().item())
                if denom > 1e-12:
                    proj_coeff = float((item * merged).sum().item()) / denom
                    ortho = item - proj_coeff * merged
                else:
                    ortho = item
            else:
                # Two-pass Classical Gram-Schmidt eliminates floating-point drift from near-duplicates.
                ortho = item - q_basis @ (q_basis.T @ item)
                ortho = ortho - q_basis @ (q_basis.T @ ortho)
            if float(ortho.norm().item()) <= rel_tol:
                continue
            merged = merged + ortho
            if q_basis is None or q_basis.shape[1] < out_dim:
                u_new, s_new, _ = torch.linalg.svd(ortho, full_matrices=False)
                # Rank is judged against the original adapter magnitude, never noise residual's own max SV.
                keep_new = s_new > rel_tol
                if keep_new.any():
                    cols = u_new[:, keep_new]
                    if q_basis is None:
                        q_basis = cols
                    else:
                        # Reorthogonalize candidate columns against q_basis and drop dependent directions.
                        for _ in range(2):
                            cols = cols - q_basis @ (q_basis.T @ cols)
                        col_norms = torch.linalg.norm(cols, dim=0)
                        indep = col_norms > 0.1
                        if indep.any():
                            cols = cols[:, indep] / col_norms[indep].unsqueeze(0)
                            q_add, r_add = torch.linalg.qr(cols, mode="reduced")
                            diag = r_add.diagonal().abs()
                            valid = diag > 0.1
                            if valid.any():
                                q_add = q_add[:, valid]
                                # Final reorthogonalization against existing basis keeps Q orthonormal.
                                q_add = q_add - q_basis @ (q_basis.T @ q_add)
                                q_add_norms = torch.linalg.norm(q_add, dim=0)
                                q_add = q_add[:, q_add_norms > 0.1]
                                if q_add.shape[1] > 0:
                                    q_add = q_add / torch.linalg.norm(q_add, dim=0, keepdim=True)
                                    q_basis = torch.cat([q_basis, q_add], dim=1)[:, :out_dim]
        return merged
    raise ConfigError(f"Unknown adapter merge method {method}")


def export_single_file_safetensors(
    path,
    deltas,
    metadata=None,
    *,
    export_format: str = "arrietty",
    rank: int | None = None,
    alpha: float | None = None,
):
    """Encode dense deltas as LoRA up/down pairs in Arrietty, ComfyUI ACE-Step, or Kohya format."""
    from safetensors.torch import save_file

    if export_format not in ("arrietty", "comfyui_acestep", "kohya_lora"):
        raise ConfigError(f"Unsupported adapter export_format: {export_format}")

    if rank is not None and (type(rank) is not int or rank < 1):
        raise ConfigError("export_single_file_safetensors rank must be a positive integer or None")
    if alpha is not None and (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not math.isfinite(alpha)
        or float(alpha) <= 0.0
    ):
        raise ConfigError("export_single_file_safetensors alpha must be a finite positive number")

    tensors = {}
    origins = {}
    inferred_rank = 0
    for key, delta in deltas.items():
        origin = key.removesuffix(".bias")
        if export_format == "comfyui_acestep":
            name = "diffusion_model." + origin
        elif export_format == "kohya_lora":
            name = "lora_unet_" + origin.replace(".", "_")
        else:
            name = "lora_" + origin.replace(".", "_")
        if origins.setdefault(name, origin) != origin:
            raise ConfigError(f"Adapter export name collision at {name}")
        if delta.ndim == 1:
            tensors[name + ".diff_b"] = delta.cpu().contiguous()
            continue
        rows, cols = delta.shape
        dim = min(rows, cols)
        if rank is not None and rank < dim:
            u, s, vh = torch.linalg.svd(delta.detach().float(), full_matrices=False)
            eff_rank = min(rank, len(s))
            inferred_rank = max(inferred_rank, eff_rank)
            alpha_val = float(alpha if alpha is not None else eff_rank)
            scale_comp = math.sqrt(eff_rank / alpha_val)
            sqrt_s = s[:eff_rank].clamp_min(0.0).sqrt() * scale_comp
            up = (u[:, :eff_rank] * sqrt_s[None, :]).to(dtype=delta.dtype).cpu().contiguous()
            down = (sqrt_s[:, None] * vh[:eff_rank, :]).to(dtype=delta.dtype).cpu().contiguous()
        else:
            inferred_rank = max(inferred_rank, dim)
            alpha_val = float(alpha if alpha is not None else dim)
            scaled_delta = (delta.detach().float() * (dim / alpha_val)).to(dtype=delta.dtype).cpu()
            identity = torch.eye(dim, dtype=delta.dtype)
            up, down = (scaled_delta, identity) if rows >= cols else (identity, scaled_delta)
        tensors[name + ".lora_up.weight"] = up.contiguous()
        tensors[name + ".lora_down.weight"] = down.contiguous()
        tensors[name + ".alpha"] = torch.tensor(alpha_val)

    safe_meta = {str(k): str(v) for k, v in (metadata or {}).items()}
    if export_format in ("comfyui_acestep", "kohya_lora"):
        dim_meta = int(rank if rank is not None else inferred_rank or 1)
        alpha_meta = float(alpha if alpha is not None else dim_meta)
        safe_meta.setdefault("export_format", export_format)
        safe_meta.setdefault("ss_network_module", "networks.lora")
        safe_meta.setdefault("ss_network_dim", str(dim_meta))
        safe_meta.setdefault("ss_network_alpha", str(alpha_meta))

    path = Path(path)
    if path.exists():
        raise ConfigError(f"Refusing to overwrite an existing adapter: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, path, metadata=safe_meta or None)


def _adapter_modules(state, target):
    from arrietty.training.peft_native import ADAPTER_KEYS

    modules = {}
    for key, tensor in state.items():
        name, _, field = key.removeprefix("base_model.model.").rpartition(".")
        if not name or field not in ADAPTER_KEYS:
            raise ConfigError(f"Unknown {target} adapter tensor: {key}")
        parts = modules.setdefault(name, {})
        if field in parts:
            raise ConfigError(f"Duplicate {target} adapter tensor: {key}")
        parts[field] = tensor
    for name, parts in modules.items():
        if ("lora_A" in parts) != ("lora_B" in parts):
            raise ConfigError(f"Incomplete {target} LoRA pair: {name}")
    return modules


def declared_names(value):
    if (not isinstance(value, (list, tuple)) or not value
            or any(not isinstance(name, str) or not name.strip() for name in value)
            or len(set(value)) != len(value)):
        raise ConfigError("Missing or invalid declared targets for adapter")
    return set(value)


def validate_target_families(names, declared, *, require_all=True, partial_suffix=False):
    families = declared_names(declared)
    separator = "" if partial_suffix else "."
    matched = set()
    for name in names:
        hits = {suffix for suffix in families if name == suffix or name.endswith(separator + suffix)}
        if not hits:
            raise ConfigError(f"Adapter projection {name} differs from declared targets")
        matched.update(hits)
    if require_all and matched != families:
        raise ConfigError("Adapter tensors differ from declared targets")


def _peft_targets(model, declared):
    if isinstance(declared, str):
        if declared.lower() == "all-linear":
            output = getattr(model, "get_output_embeddings", lambda: None)()
            targets = set()
            for name, layer in model.named_modules():
                # Wrapped linear layers own additional linear factors and a base layer.
                if not name or layer is output or any(parent in targets for parent in _parents(name)):
                    continue
                base = getattr(layer, "base_layer", getattr(layer, "base", layer))
                if isinstance(base, torch.nn.Linear):
                    targets.add(name)
            return targets
        try:
            pattern = re.compile(declared)
        except re.error as exc:
            raise ConfigError("Invalid PEFT declared targets pattern") from exc
        return {name for name, _ in model.named_modules() if name and pattern.fullmatch(name)}
    expected = set()
    for suffix in declared_names(declared):
        matches = {name for name, _ in model.named_modules() if name == suffix or name.endswith("." + suffix)}
        if not matches or expected.intersection(matches):
            raise ConfigError("Invalid PEFT declared targets")
        expected.update(matches)
    return expected


def _parents(name):
    while "." in name:
        name = name.rsplit(".", 1)[0]
        yield name


def validate_rank_map(metadata, modules, *, prefix=""):
    """Rank overrides can cover a subset of the adapter, but cannot name absent projections."""
    ranks = {}
    for source in (metadata, metadata.get("adapter_options", {})):
        if not isinstance(source, dict):
            raise ConfigError("Invalid adapter_options")
        overrides = source.get("rank_map", {})
        if not isinstance(overrides, dict):
            raise ConfigError("Invalid adapter rank_map")
        for name, rank in overrides.items():
            if not isinstance(name, str) or not name.strip() or type(rank) is not int or rank < 1:
                raise ConfigError("Invalid adapter rank_map entry")
            if prefix and not name.startswith(prefix):
                name = prefix + name
            if name not in modules:
                raise ConfigError(f"Adapter rank_map projection is missing: {name}")
            ranks[name] = rank
    return ranks


def module_metadata(metadata, name):
    rank = metadata.get("rank_map", {}).get(name, metadata["rank"])
    rank = metadata.get("adapter_options", {}).get("rank_map", {}).get(name, rank)
    if type(rank) is not int or rank < 1:
        raise ConfigError("Invalid adapter module rank")
    return {**metadata, "rank": rank}


class MultiLoraController:
    def _projections(self, model, target, root, meta, layout, scaled, index):
        path = Path(root)
        if target == "lm" and meta.get("backend") == "songgeneration" and (path / "transformer").is_dir():
            for branch in ("transformer", "transformer2"):
                folder = path / branch
                try:
                    config = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    raise ConfigError(f"Missing SongGeneration adapter in {folder}") from exc
                if not isinstance(config, dict) or config.get("peft_type") != "LORA":
                    raise ConfigError(f"Expected a PEFT LoRA in {folder}")
                for name, gate, parts, local in self._projections(
                    model.get_submodule(branch), target, folder, {"peft": config}, layout, scaled, index
                ):
                    yield f"{branch}.{name}", gate, parts, local
            return
        if path.is_dir():
            path = path / ("adapter_model.safetensors" if (path / "adapter_model.safetensors").exists() else "lora.pt")
        if path.suffix == ".safetensors":
            from safetensors.torch import load_file

            state = load_file(str(path), device="cpu")
        else:
            state = torch.load(path, map_location="cpu", weights_only=True)
        if not state or any(not torch.isfinite(value).all() for value in state.values()):
            raise ConfigError(f"Empty or nonfinite adapter: {path}")
        # PEFT checkpoints name factor tensors as submodule weights.
        peft = meta.get("peft", meta)
        is_peft = "r" in peft and "lora_alpha" in peft
        if is_peft:
            if peft.get("rank_pattern") or peft.get("alpha_pattern") or peft.get("use_dora"):
                raise ConfigError("PEFT stacks require ordinary LoRA with global rank and alpha")
            meta = {**meta, "rank": peft["r"], "alpha": peft["lora_alpha"],
                    "use_rslora": peft.get("use_rslora", False), "bias": peft.get("bias", "none")}
            state = {key.removesuffix(".weight"): value for key, value in state.items()}
        declaration = meta
        meta = {**meta, **meta.get("adapter_options", {})}
        wrapped_rhythm = meta.get("backend") == "diffrhythm2" and meta.get("format") != "arrietty-native-v1"
        if "lora_rank" in meta:
            meta.setdefault("rank", meta["lora_rank"])
            meta.setdefault("alpha", meta.get("lora_alpha"))
        if not meta.get("rank") or not meta.get("alpha"):
            raise ConfigError(f"Missing adapter rank or alpha for {path}")
        identity = state.pop("__frozen_base__", False)
        modules = _adapter_modules(state, target)
        prefix = "transformer." if wrapped_rhythm else ""
        meta["rank_map"] = validate_rank_map(declaration, modules, prefix=prefix)
        if is_peft:
            declared = peft.get("target_modules")
        elif declaration.get("format") == "arrietty-native-v1":
            declared = declaration.get("target_modules")
        elif declaration.get("format") == "arrietty-original-diffsinger-lora-v1":
            declared = declaration.get("targets")
        elif wrapped_rhythm or declaration.get("backend") == "heartlib" or "matched_modules" in declaration:
            declared = declaration.get("matched_modules")
        else:
            declared = declaration.get("target_modules")
        if is_peft:
            expected = _peft_targets(model, declared)
        elif declaration.get("backend") == "aria" and declaration.get("format") != "arrietty-native-v1":
            inventory = declared_names(declaration.get("tensor_names"))
            expected = {key.rpartition(".")[0] for key in inventory}
            count = declaration.get("module_count")
            if inventory != state.keys() or type(count) is not int or count != len(expected):
                raise ConfigError("Aria adapter tensor inventory or module count differs from declared targets")
            validate_target_families(expected, declared)
        else:
            expected = {prefix + name for name in declared_names(declared)}
        if expected != modules.keys():
            raise ConfigError("Adapter tensors differ from declared targets")
        for name, parts in modules.items():
            local = module_metadata(meta, name)
            kind = local.get("adapter_kind", "lora")
            local.setdefault("adapter_type", "dora_rows" if kind == "dora" else kind)
            yield name, 0.0 if identity else 1.0, parts, local

    def native_entries(self, backend, variant=None, base_hash=None):
        """Read metadata for native adapter folders without importing their trainers."""
        entries = {}
        for index, slot in enumerate(self.slots):
            path = Path(slot.adapter_path)
            root = path if path.is_dir() else path.parent
            if backend == "songgeneration" and (path / "transformer").is_dir() and base_hash is None:
                entries[index] = path, {"backend": backend}
                continue
            metadata = root / "metadata.json"
            native_config = root / "adapter_config.json"
            if not metadata.is_file() or ((root / "lora.pt").is_file() and native_config.is_file()):
                metadata = native_config
            try:
                meta = json.loads(metadata.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ConfigError(f"Cannot read adapter metadata in {root}") from exc
            if not isinstance(meta, dict) or meta.get("backend", backend) != backend:
                raise ConfigError(f"Incompatible {backend} adapter in {root}")
            if variant and any(meta.get(k, variant) != variant for k in ("model_variant", "variant", "base_model")):
                raise ConfigError(f"Incompatible {backend} adapter variant in {root}")
            if base_hash is not None and meta.get("base_sha256") != base_hash:
                raise ConfigError(f"Incompatible {backend} adapter base in {root}")
            entries[index] = path, meta
        return entries

    def _scale_inputs(self, model, target, layout, scaled, handles):
        """Backend hook for residual scaling in recurrent layers."""

    def __init__(self, slots, method="linear", *, block_eq_bands=None, measured_profile=None):
        self.slots = tuple(slots)
        if len(self.slots) > MAX_MULTILORA_SLOTS:
            raise ConfigError(f"At most {MAX_MULTILORA_SLOTS} adapters are supported")
        self.method = method
        self.block_eq_bands = block_eq_bands
        self.measured_profile = measured_profile
        self.set_step(0, 1)

    def _layer_eq_gain(self, key: str, depth: int, index: int) -> float:
        from arrietty.training.peft_native import classify_layer_eq, parse_block_eq_bands

        slot_eq = getattr(self.slots[index], "block_eq_bands", ()) if index < len(self.slots) else ()
        gain = 1.0
        if self.block_eq_bands:
            gain *= classify_layer_eq(
                key, depth, parse_block_eq_bands(self.block_eq_bands), measured_profile=self.measured_profile
            )
        if slot_eq:
            gain *= classify_layer_eq(
                key, depth, parse_block_eq_bands(slot_eq), measured_profile=self.measured_profile
            )
        return gain

    def set_step(self, index, steps, *, skip=0):
        self.progress = index / max(1, steps)
        self.skip = index < skip

    def scales(self, target):
        return [getattr(slot, target + "_scale") if slot.step_interval_start <= self.progress < slot.step_interval_end
                and not (target == "dit" and self.skip) else 0 for slot in self.slots]

    def _delta(self, entries, target, *, export=False):
        scales = [getattr(slot, target + "_scale") for slot in self.slots] if export else self.scales(target)
        active = [(delta, scales[i]) for i, delta in entries if scales[i]]
        if not active:
            return None
        return merge_multiple_adapters(*zip(*active), method=self.method)

    def validate_export(self, lm_adapters, skip=0):
        if (skip or any(s.step_interval_start > 0 or s.step_interval_end < 1 for s in self.slots)
                or any(meta.get("loop_residual_scaling") for _, meta in lm_adapters.values())):
            raise ConfigError("Static export cannot represent adapter intervals, early skipping or loop residual scaling")

    @contextmanager
    def attach(self, model, target, adapters, *, layout=None, export=None):
        """Install temporary forward hooks, restoring the model on exit."""
        from arrietty.training.peft_native import infer_layer_depth, merged_weight, validate_shapes

        # Keep the primary PEFT layers active, resolving paths relative to their original model.
        if hasattr(model, "peft_config") and callable(getattr(model, "get_base_model", None)):
            model = model.get_base_model()
        if export is not None:
            self.validate_export(adapters if target == "lm" else {}, self.skip)
        has_eq = bool(self.block_eq_bands) or any(getattr(s, "block_eq_bands", ()) for s in self.slots)
        depth = infer_layer_depth(name for name, _ in model.named_modules()) if has_eq else 1
        updates = {}
        factors = {}
        scaled = set()
        for index, (root, meta) in adapters.items():
            for key, gate, parts, local in self._projections(model, target, root, meta, layout, scaled, index):
                layer = model.get_submodule(key)
                validate_shapes(layer.weight.shape, parts, local, target)
                eq_gain = self._layer_eq_gain(key, depth, index) if has_eq else 1.0
                effective_gate = gate * eq_gain
                if self.method == "linear" and export is None and local.get("adapter_type", "lora") == "lora":
                    # Keep ordinary stacks low rank, including the frozen PiSSA subtraction.
                    rank = local["rank"]
                    scale = effective_gate * local["alpha"] / (math.sqrt(rank) if local.get("use_rslora") else rank)
                    initial = None
                    if "initial_A" in parts:
                        initial = (parts["initial_A"].to(layer.weight), parts["initial_B"].to(layer.weight))
                    factors.setdefault(key, []).append((
                        index, parts["lora_A"].to(layer.weight), parts["lora_B"].to(layer.weight), initial, scale,
                    ))
                else:
                    weight = layer.weight.detach().float().cpu()
                    delta = (merged_weight(weight, parts, local) - weight) * effective_gate
                    if not torch.isfinite(delta).all():
                        raise ConfigError(f"Nonfinite adapter delta for {key}")
                    updates.setdefault((key, False), []).append((index, delta))
                if "base_bias" in parts:
                    if layer.bias is None or parts["base_bias"].shape != (layer.weight.shape[0],):
                        raise ConfigError(f"Invalid adapter bias for {key}")
                    base_bias = getattr(layer, "original_bias", layer.bias)
                    bias = (parts["base_bias"] - base_bias.detach().float().cpu()) * effective_gate
                    updates.setdefault((key, True), []).append((index, bias))
                elif layer.bias is not None and local.get("bias") in ("all", "lora_only"):
                    raise ConfigError(f"Missing adapter bias for {key}")

        def hook(entries, bias):
            cached = None
            previous = None

            def apply(module, args, output):
                nonlocal previous, cached
                current = self.scales(target)
                if current != previous:
                    delta = self._delta(entries, target)
                    cached = None if delta is None else delta.to(output)
                    previous = current
                if cached is None:
                    return output
                return output + (cached if bias else F.linear(args[0].to(output), cached))

            return apply

        def low_rank(entries):
            def apply(module, args, output):
                scales = self.scales(target)
                for index, down, up, initial, scale in entries:
                    if scales[index]:
                        x = args[0].to(down)
                        update = F.linear(F.linear(x, down), up).float()
                        if initial is not None:
                            update = update - F.linear(F.linear(x, initial[0]), initial[1]).float()
                        output = output + (update * (scale * scales[index])).to(output)
                return output
            return apply

        handles = []
        try:
            for key, entries in factors.items():
                handles.append(model.get_submodule(key).register_forward_hook(low_rank(entries)))
            self._scale_inputs(model, target, layout, scaled, handles)
            for (key, bias), entries in updates.items():
                layer = model.get_submodule(key)
                handles.append(layer.register_forward_hook(hook(entries, bias)))
                if export is not None:
                    value = self._delta(entries, target, export=True)
                    if value is not None:
                        export[target + "." + key + (".bias" if bias else "")] = value
            yield self
        finally:
            for handle in handles:
                handle.remove()


def extract_model_eq_lora(
    model_or_adapter,
    block_eq_bands,
    *,
    rank: int | None = None,
    output_path: str | Path | None = None,
    export_format: str = "arrietty",
    metadata: dict[str, object] | None = None,
) -> dict[str, object]:
    """Extract an EQ-shaped LoRA via SVD from a model or delta mapping without retraining.

    Each 2D projection delta is scaled by ``classify_layer_eq`` (6 depth bands x
    3 layer-type multipliers) and factorized as ``U_r diag(sqrt(S_r))`` /
    ``diag(sqrt(S_r)) Vh_r``. Passing ``rank=None`` (or ``rank >= min(rows, cols)``)
    reconstructs the EQ-scaled delta within floating-point precision (``< 1e-4``).
    """
    from safetensors.torch import save_file
    from arrietty.training.peft_native import (
        ADAPTER_TYPES,
        _delta,
        adapter_parts,
        classify_layer_eq,
        infer_layer_depth,
        parse_block_eq_bands,
    )

    if export_format not in ("arrietty", "comfyui_acestep", "kohya_lora"):
        raise ConfigError(f"Unsupported adapter export_format: {export_format}")
    if rank is not None and (type(rank) is not int or rank < 1):
        raise ConfigError("extract_model_eq_lora rank must be a positive integer or None")

    bands = parse_block_eq_bands(block_eq_bands)
    deltas: dict[str, torch.Tensor] = {}
    if isinstance(model_or_adapter, dict):
        for key, value in model_or_adapter.items():
            if not isinstance(value, torch.Tensor):
                raise ConfigError(f"Expected tensor delta for {key}")
            deltas[key] = value.detach().float()
    elif hasattr(model_or_adapter, "named_modules"):
        for name, module in model_or_adapter.named_modules():
            if not isinstance(module, ADAPTER_TYPES):
                continue
            parts = {k: v.detach().float() for k, v in adapter_parts(module).items()}
            base_weight = module.base.weight.detach().float()
            scale = float(getattr(module, "scaling", getattr(module, "scale", 1.0)))
            deltas[name] = _delta(base_weight, parts, scale)
    else:
        raise ConfigError("model_or_adapter must be a torch.nn.Module or a dict of delta tensors")

    if not deltas:
        raise ConfigError("No adapter deltas available for Model EQ extraction")

    depth = infer_layer_depth(deltas.keys())
    tensors: dict[str, torch.Tensor] = {}
    origins: dict[str, str] = {}
    layer_scales: dict[str, float] = {}
    max_err = 0.0
    max_rank = 0

    for key, raw_delta in deltas.items():
        origin = key.removesuffix(".bias")
        gain = classify_layer_eq(origin, depth, bands)
        layer_scales[key] = gain
        scaled = raw_delta * gain
        if export_format == "comfyui_acestep":
            name = "diffusion_model." + origin
        elif export_format == "kohya_lora":
            name = "lora_unet_" + origin.replace(".", "_")
        else:
            name = "lora_" + origin.replace(".", "_")
        if origins.setdefault(name, origin) != origin:
            raise ConfigError(f"Model EQ export name collision at {name}")
        if scaled.ndim == 1:
            tensors[name + ".diff_b"] = scaled.cpu().contiguous()
            continue
        if scaled.ndim != 2:
            raise ConfigError(f"Expected 1D or 2D delta for {key}, got {scaled.ndim}D")
        u, s, vh = torch.linalg.svd(scaled, full_matrices=False)
        eff_rank = len(s) if rank is None else min(rank, len(s))
        max_rank = max(max_rank, eff_rank)
        sqrt_s = s[:eff_rank].clamp_min(0.0).sqrt()
        up = (u[:, :eff_rank] * sqrt_s[None, :]).contiguous()
        down = (sqrt_s[:, None] * vh[:eff_rank, :]).contiguous()
        err = float((up @ down - scaled).abs().max().item()) if scaled.numel() else 0.0
        max_err = max(max_err, err)
        tensors[name + ".lora_up.weight"] = up.cpu().contiguous()
        tensors[name + ".lora_down.weight"] = down.cpu().contiguous()
        tensors[name + ".alpha"] = torch.tensor(float(eff_rank))

    saved_path: str | None = None
    if output_path is not None:
        out = Path(output_path)
        if out.exists():
            raise ConfigError(f"Refusing to overwrite an existing adapter: {out}")
        out.parent.mkdir(parents=True, exist_ok=True)
        meta = {str(k): str(v) for k, v in (metadata or {}).items()}
        meta.update({
            "export_format": export_format,
            "model_eq_bands": json.dumps(bands, sort_keys=True),
            "ss_network_module": "networks.lora",
            "ss_network_dim": str(max_rank or 1),
            "ss_network_alpha": str(float(max_rank or 1)),
        })
        save_file(tensors, out, metadata=meta)
        saved_path = str(out)

    return {
        "tensors": tensors,
        "rank": max_rank,
        "max_reconstruction_error": max_err,
        "layer_scales": layer_scales,
        "output_path": saved_path,
        "bands": bands,
    }


def make_anti_memorization_constraint(
    train_latents,
    *,
    strength: float = 0.15,
    early_t_min: float = 0.4,
    sim_threshold: float = 0.85,
):
    """Build an inference-time AMG/RG repulsive guidance hook for ``sample_dit_flow(..., constraint=...)``.

    During early structural steps (``t >= early_t_min``), if the evolving latent ``x`` approaches
    a training-set reference latent above ``sim_threshold`` cosine similarity, applies a norm-preserving
    repulsive step orthogonal to the nearest memorized training latent.
    """
    if not math.isfinite(strength) or strength < 0.0:
        raise ConfigError("Anti-memorization strength must be finite and non-negative")
    if not math.isfinite(early_t_min) or not (0.0 <= early_t_min <= 1.0):
        raise ConfigError("early_t_min must be within [0.0, 1.0]")
    if not math.isfinite(sim_threshold) or not (-1.0 <= sim_threshold <= 1.0):
        raise ConfigError("sim_threshold must be within [-1.0, 1.0]")

    if isinstance(train_latents, (list, tuple)):
        if not train_latents:
            raise ConfigError("train_latents must not be empty")
        bank = torch.stack([torch.as_tensor(item, dtype=torch.float32).reshape(-1) for item in train_latents], dim=0)
    else:
        raw = torch.as_tensor(train_latents, dtype=torch.float32)
        if raw.ndim == 1:
            bank = raw.unsqueeze(0)
        elif raw.ndim >= 2:
            bank = raw.reshape(raw.shape[0], -1)
        else:
            raise ConfigError("train_latents must be at least 1D")
    if not bank.numel() or not torch.isfinite(bank).all():
        raise ConfigError("train_latents must be finite and non-empty")
    bank_norm = F.normalize(bank, dim=-1, eps=1e-8)

    def constraint(x: torch.Tensor, t: float) -> torch.Tensor:
        t_val = float(t.item() if isinstance(t, torch.Tensor) else t)
        if strength <= 0.0 or t_val < early_t_min:
            return x
        orig_shape = x.shape
        orig_dtype = x.dtype
        xf = x.float()
        batched = xf.reshape(1, -1) if xf.numel() == bank_norm.shape[1] else xf.reshape(xf.shape[0], -1)
        if batched.shape[1] != bank_norm.shape[1]:
            raise ConfigError(
                f"Anti-memorization latent size mismatch: got {batched.shape[1]}, expected {bank_norm.shape[1]}"
            )
        ref = bank_norm.to(device=batched.device)
        norms = batched.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        unit = batched / norms
        sims = unit @ ref.T  # [B, N_train]
        max_sim, nn_idx = sims.max(dim=-1)
        out = batched.clone()
        for row_idx in range(batched.shape[0]):
            sim_val = float(max_sim[row_idx].item())
            if sim_val <= sim_threshold:
                continue
            nearest = ref[nn_idx[row_idx]]
            excess = (sim_val - sim_threshold) / max(1e-6, 1.0 - sim_threshold)
            # Rotate away from the nearest memorized latent while strictly preserving L2 norm.
            cur_vec = unit[row_idx]
            if cur_vec.numel() == 1:
                out[row_idx] = -cur_vec * norms[row_idx]
                continue
            proj = torch.dot(cur_vec, nearest).clamp(-1.0, 1.0)
            perp = cur_vec - proj * nearest
            perp_norm = float(perp.norm().item())
            if perp_norm < 1e-5:
                # Exact or near-exact collinear match: construct deterministic orthogonal direction.
                basis_idx = int(nearest.abs().argmin().item())
                basis = torch.zeros_like(nearest)
                basis[basis_idx] = 1.0
                ortho_raw = basis - nearest[basis_idx] * nearest
                ortho = ortho_raw / ortho_raw.norm().clamp_min(1e-8)
            else:
                ortho = perp / perp_norm
            cur_angle = math.acos(float(proj.item()))
            delta_angle = min(math.pi * 0.5, float(strength) * (0.5 + 0.5 * excess) * (math.pi * 0.5))
            target_angle = min(math.pi * 0.75, cur_angle + delta_angle)
            rotated = math.cos(target_angle) * nearest + math.sin(target_angle) * ortho
            out[row_idx] = (rotated / rotated.norm().clamp_min(1e-8)) * norms[row_idx]
        return out.reshape(orig_shape).to(dtype=orig_dtype)

    return constraint
