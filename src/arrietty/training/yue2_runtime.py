"""Pinned YuE2 imports, checkpoint resolution, and portable PEFT adapters."""
from __future__ import annotations

import importlib
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

from arrietty.training import music_ar
from arrietty.config import ConfigError

SOURCE_REVISION = "92a73cc7652fcc1f937855e4b765e0a0edd7ff2e"
FORMAT_VERSION = 5
SUPPORTED_FORMAT_VERSIONS = (2, 3, 4, 5)
ATTENTION_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
PAIRED_ADAPTER_KIND = "paired"
BRANCH_OBJECTIVES = {"ar": "semantic", "nar": "acoustic"}


def import_runtime(config):
    source = config.trainer.vendor_repo
    if source is None or not (source / "src" / "yue2" / "modeling_yue2.py").is_file():
        raise ConfigError("YuE2 requires trainer.vendor_repo pointing to vendor/YuE2")
    package = (source / "src" / "yue2").resolve()
    loaded = sys.modules.get("yue2")
    if loaded is not None and Path(loaded.__file__).resolve().parent != package:
        raise ConfigError("A different YuE2 runtime is already loaded; use a separate worker")
    path = str(package.parent)
    if path not in sys.path:
        sys.path.insert(0, path)
    return importlib.import_module("yue2")


def model_paths(config):
    """Use provisioned assets first, and honor explicit local model overrides."""
    from yue2.storage import resolve_model

    root = config.trainer.checkpoints_dir
    base = config.trainer.base_model or "m-a-p/YuE2-3B"
    vae = config.yue2.vae_model
    if base == "m-a-p/YuE2-3B" and (root / "YuE2-3B" / "config.json").is_file():
        base = str(root / "YuE2-3B")
    if vae == "m-a-p/YuE2-Vae" and (root / "YuE2-Vae" / "config.json").is_file():
        vae = str(root / "YuE2-Vae")
    offline = config.trainer.asset_offline_mode or not config.trainer.auto_download_checkpoints
    kwargs = dict(local_files_only=offline, cache_dir=config.yue2.cache_dir)
    return resolve_model(base, **kwargs), resolve_model(vae, **kwargs)


def realaudio_assets(config, components):
    """Provision the community encoder, companion, or regularizer next to the checkpoints."""
    from arrietty.assets.yue2_realaudio import ensure_realaudio_assets, realaudio_dir

    allow = config.trainer.auto_download_checkpoints and not config.trainer.asset_offline_mode
    choices = {
        "encoder": str(getattr(config.yue2, "semantic_encoder", "mothersuperior-v4")),
        "companion": str(getattr(config.yue2, "nar_companion", "mothersuperior-v4")),
    }
    return ensure_realaudio_assets(realaudio_dir(config.trainer.checkpoints_dir), components,
                                   allow_download=allow, choices=choices)


def runtime_identity(config):
    """Hash the reviewed Python runtime without including its local path."""
    from yue2.storage import identity, sha256_file

    package = (Path(config.trainer.vendor_repo) / "src" / "yue2").resolve()
    files = {file.name: sha256_file(file) for file in sorted(package.glob("*.py"))}
    if not files:
        raise ConfigError("YuE2 runtime contains no Python sources")
    return identity(files)


def checkpoint_identities(model_dir, vae_dir):
    """Return content identities for the exact base model and VAE weights."""
    from yue2.storage import model_identity

    return {"mot": model_identity(model_dir), "vae": model_identity(vae_dir)}


def verify_adapter_identities(metadata, weights, runtime_sha256):
    if metadata.get("dialect") == "yue2-flat-lora-v1":
        # Community flat adapters declare a Hub base-model identity rather than
        # Arrietty's content hashes. Shape/key validation is performed at merge.
        return
    for key in ("mot", "vae"):
        if metadata["weights"].get(key) != weights.get(key):
            raise ConfigError(f"YuE2 adapter {key} checkpoint identity differs")
    if metadata["runtime_sha256"] != runtime_sha256:
        raise ConfigError("YuE2 adapter runtime identity differs")


def adapter_path(path):
    path = Path(path)
    if (path / "final_adapter" / "adapter_config.json").is_file():
        path /= "final_adapter"
    if not (path / "adapter_config.json").is_file():
        raise ConfigError(f"YuE2 PEFT adapter is missing: {path}")
    return path


def _metadata_path(path: Path) -> Path:
    """Locate metadata without mistaking a paired bundle for a PEFT adapter."""
    direct = path / "arrietty_adapter.json"
    if direct.is_file():
        return direct
    bundled = path / "final_adapter" / "arrietty_adapter.json"
    if bundled.is_file():
        return bundled
    resolved = adapter_path(path)
    return resolved / "arrietty_adapter.json"


def adapter_metadata(path):
    path = Path(path)
    metadata = _metadata_path(path)
    if not metadata.is_file():
        if (path / "lora.safetensors").is_file():
            return inspect_flat_adapter(path)
        raise ConfigError("YuE2 adapter requires arrietty_adapter.json")
    try:
        result = json.loads(metadata.read_text(encoding="utf-8"))
    except (ValueError, UnicodeError) as exc:
        raise ConfigError("Invalid YuE2 adapter metadata JSON") from exc
    if (not isinstance(result, dict) or result.get("backend") != "yue2"
            or result.get("format_version") not in SUPPORTED_FORMAT_VERSIONS):
        raise ConfigError("Not a supported Arrietty YuE2 adapter")
    if result.get("source_revision") != SOURCE_REVISION:
        raise ConfigError("YuE2 adapter was created for a different runtime revision")
    if (not isinstance(result.get("weights"), dict)
            or set(result["weights"]) != {"mot", "vae"}
            or not isinstance(result.get("runtime_sha256"), str)):
        raise ConfigError("YuE2 adapter is missing checkpoint/runtime identities")
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _flat_config(path: Path) -> dict[str, Any]:
    try:
        config = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeError) as exc:
        raise ConfigError("Invalid YuE2 flat adapter_config.json") from exc
    required = {"rank", "alpha", "tensors", "base_model"}
    if not isinstance(config, dict) or not required <= set(config):
        raise ConfigError("YuE2 flat adapter config is missing rank/alpha/tensors/base_model")
    if (isinstance(config["rank"], bool) or not isinstance(config["rank"], int)
            or config["rank"] <= 0 or isinstance(config["tensors"], bool)
            or not isinstance(config["tensors"], int) or config["tensors"] <= 0):
        raise ConfigError("YuE2 flat adapter rank and tensor count must be positive integers")
    if (isinstance(config["alpha"], bool)
            or not isinstance(config["alpha"], (int, float))
            or not math.isfinite(float(config["alpha"])) or float(config["alpha"]) <= 0):
        raise ConfigError("YuE2 flat adapter alpha must be positive")
    if not isinstance(config["base_model"], str) or not config["base_model"]:
        raise ConfigError("YuE2 flat adapter base_model must be a nonempty string")
    return config


def load_flat_adapter(path):
    """Load and strictly validate the community flat ``lora_A/B`` dialect."""
    import torch
    from safetensors.torch import load_file

    path = Path(path)
    config = _flat_config(path)
    try:
        tensors = load_file(str(path / "lora.safetensors"), device="cpu")
    except Exception as exc:
        raise ConfigError("Invalid YuE2 flat LoRA safetensors") from exc
    if len(tensors) != config["tensors"] or len(tensors) % 2:
        raise ConfigError("YuE2 flat LoRA tensor count differs from adapter_config.json")
    keys = set(tensors)
    bases = {key[:-7] for key in keys if key.endswith(".lora_A")}
    expected = {f"{base}.{suffix}" for base in bases for suffix in ("lora_A", "lora_B")}
    if keys != expected:
        raise ConfigError("YuE2 flat LoRA requires one lora_A/lora_B pair per target")
    rank = int(config["rank"])
    nar = bool(config.get("include_heads", False)) and not bool(config.get("ar", False))
    if str(config["base_model"]) == "m-a-p/YuE2-3B":
        attention = ("q_proj", "k_proj", "v_proj", "o_proj")
        mlp = ("gate_proj", "up_proj", "down_proj")
        prefix = "nar_" if nar else ""
        official = {
            *(f"model.layers.{index}.{prefix}self_attn.{projection}"
              for index in range(28) for projection in attention),
            *(f"model.layers.{index}.{prefix}mlp.{projection}"
              for index in range(28) for projection in mlp),
        }
        if nar:
            official.update({"vae2llm", "llm2vae"})
        if bases != official:
            raise ConfigError("YuE2 flat LoRA targets differ from the YuE2-3B architecture")
    for base in bases:
        is_head = base in {"vae2llm", "llm2vae"}
        is_nar = ".nar_self_attn." in base or ".nar_mlp." in base
        is_ar = (".self_attn." in base or ".mlp." in base) and not is_nar
        if nar and not (is_nar or is_head):
            raise ConfigError(f"YuE2 NAR flat adapter targets the wrong branch: {base}")
        if not nar and not is_ar:
            raise ConfigError(f"YuE2 AR flat adapter targets the wrong branch: {base}")
        down, up = tensors[f"{base}.lora_A"], tensors[f"{base}.lora_B"]
        if down.ndim != 2 or up.ndim != 2 or down.shape[0] != rank or up.shape[1] != rank:
            raise ConfigError(f"YuE2 flat LoRA rank/shape mismatch at {base}")
        if (not down.is_floating_point() or not up.is_floating_point()
                or not torch.isfinite(down).all() or not torch.isfinite(up).all()):
            raise ConfigError("YuE2 flat LoRA contains non-finite tensors")
    heads = {base for base in bases if base in {"vae2llm", "llm2vae"}}
    if nar and heads != {"vae2llm", "llm2vae"}:
        raise ConfigError("YuE2 NAR flat adapter must include both latent projection heads")
    return tensors, config, ("nar" if nar else "ar")


def inspect_flat_adapter(path) -> dict[str, Any]:
    path = Path(path)
    tensors, config, branch = load_flat_adapter(path)
    targets = sorted({key.rsplit(".", 2)[-2] for key in tensors if key.endswith(".lora_A")})
    return {
        "format_version": FORMAT_VERSION, "backend": "yue2", "source_revision": SOURCE_REVISION,
        "adapter_kind": "single", "adapter_branch": branch,
        "objective": BRANCH_OBJECTIVES[branch], "conditioning": "semantic",
        "dialect": "yue2-flat-lora-v1", "base_model": str(config["base_model"]),
        "adapter_sha256": _sha256(path / "lora.safetensors"),
        "lora": {"rank": int(config["rank"]), "alpha": float(config["alpha"]),
                 "dropout": float(config.get("dropout", 0.0))},
        "lora_targets": targets, "tensor_count": len(tensors),
        "nar_companion": None,
    }


def apply_flat_adapter(model, path, scale):
    """Merge the custom flat dialect directly using alpha/rank scaling."""
    import torch

    if not isinstance(scale, (int, float)) or not math.isfinite(float(scale)) or scale < 0:
        raise ConfigError("YuE2 flat adapter scale must be finite and non-negative")
    tensors, config, _branch = load_flat_adapter(path)
    multiplier = float(scale) * float(config["alpha"]) / int(config["rank"])
    merged = 0
    with torch.no_grad():
        for key in sorted(tensors):
            if not key.endswith(".lora_A"):
                continue
            base = key[:-7]
            try:
                linear = model.get_submodule(base)
            except (AttributeError, KeyError) as exc:
                raise ConfigError(f"YuE2 flat LoRA target is absent from the model: {base}") from exc
            down, up = tensors[key], tensors[f"{base}.lora_B"]
            if tuple(linear.weight.shape) != (up.shape[0], down.shape[1]):
                raise ConfigError(f"YuE2 flat LoRA shape does not match model target {base}")
            delta = up.to(linear.weight.device, torch.float32) @ down.to(
                linear.weight.device, torch.float32,
            )
            linear.weight.add_((delta * multiplier).to(linear.weight.dtype))
            merged += 1
    return model, merged


def adapter_branch(metadata: dict[str, Any]) -> str:
    """Return the branch a single adapter may affect, including legacy metadata."""
    branch = metadata.get("adapter_branch")
    if branch in {"ar", "nar", "joint"}:
        return str(branch)
    objective = metadata.get("objective")
    if objective == "semantic":
        return "ar"
    if objective == "acoustic":
        return "nar"
    if objective == "joint":
        return "joint"
    # Format 2 adapters without an objective use whole-model loading; explicit
    # AR/NAR paths still require branch metadata.
    if int(metadata.get("format_version", 2)) == 2:
        return "joint"
    raise ConfigError("YuE2 adapter metadata has no valid AR/NAR branch")


def _bundle_member(root: Path, relative: object, branch: str) -> tuple[Path, dict[str, Any]]:
    if not isinstance(relative, str) or not relative.strip() or Path(relative).anchor or "\x00" in relative:
        raise ConfigError(f"YuE2 paired bundle is missing its {branch.upper()} adapter path")
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as exc:
        raise ConfigError("YuE2 paired bundle adapter paths must stay inside the bundle") from exc
    candidate = adapter_path(candidate).resolve()
    if candidate == root.resolve() or not candidate.is_relative_to(root.resolve()):
        raise ConfigError("YuE2 paired bundle adapter paths must stay inside the bundle")
    metadata = adapter_metadata(candidate)
    if adapter_branch(metadata) != branch:
        raise ConfigError(f"YuE2 paired bundle {branch.upper()} member targets the wrong branch")
    if metadata.get("dialect") not in {"peft-lora-v1", "arrietty-native-v1"}:
        raise ConfigError(f"YuE2 paired bundle {branch.upper()} member requires a PEFT LoRA")
    try:
        peft = json.loads((candidate / "adapter_config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"YuE2 paired bundle {branch.upper()} has invalid PEFT config JSON") from exc
    expected = _pair_lora(metadata.get("lora"), branch)
    if metadata.get("dialect") == "arrietty-native-v1":
        if (not isinstance(peft, dict) or peft.get("format") != "arrietty-native-v1"
                or peft.get("backend") != "yue2" or not music_ar.native_file(candidate)
                or any(type(peft.get(k)) is not int or peft[k] != expected[k] for k in ("rank", "alpha"))):
            raise ConfigError("YuE2 native rank/alpha differs from member metadata")
        return candidate, metadata
    if (not isinstance(peft, dict) or peft.get("peft_type") != "LORA"
            or type(peft.get("r")) is not int or type(peft.get("lora_alpha")) is not int
            or peft["r"] != expected["rank"] or peft["lora_alpha"] != expected["alpha"]
            or peft.get("rank_pattern") or peft.get("alpha_pattern")):
        raise ConfigError(f"YuE2 paired bundle {branch.upper()} PEFT rank/alpha differs from member metadata")
    return candidate, metadata


def _pair_branches(metadata: dict[str, Any], key: str) -> dict[str, Any]:
    branches = metadata.get(key)
    if not isinstance(branches, dict) or set(branches) != {"ar", "nar"}:
        raise ConfigError(f"YuE2 paired bundle {key} requires exactly AR and NAR entries")
    return branches


def _pair_lora(values: object, branch: str) -> dict[str, Any]:
    if not isinstance(values, dict) or any(
        type(values.get(key)) is not int or values[key] <= 0 for key in ("rank", "alpha")
    ):
        raise ConfigError(f"YuE2 paired bundle {branch.upper()} rank/alpha must be positive integers")
    return values


def resolve_adapter_components(path) -> list[tuple[str, Path, dict[str, Any]]]:
    """Resolve a legacy adapter or portable paired bundle into branch adapters."""
    root = Path(path)
    metadata = adapter_metadata(root)
    if metadata.get("adapter_kind") != PAIRED_ADAPTER_KIND:
        resolved = adapter_path(root)
        return [(adapter_branch(metadata), resolved, metadata)]
    root = _metadata_path(root).parent.resolve()
    if metadata.get("format_version") != FORMAT_VERSION or metadata.get("objective") != "paired":
        raise ConfigError("YuE2 paired bundle has invalid format or objective")
    members = _pair_branches(metadata, "adapters")
    settings_by_branch = _pair_branches(metadata, "settings")
    dialects = _pair_branches(metadata, "dialects")
    stages = _pair_branches(metadata, "stages")
    result = []
    for branch in ("ar", "nar"):
        member_path, member_metadata = _bundle_member(root, members[branch], branch)
        if member_metadata["weights"] != metadata["weights"]:
            raise ConfigError(f"YuE2 paired bundle {branch.upper()} checkpoint identities differ")
        if member_metadata["runtime_sha256"] != metadata["runtime_sha256"]:
            raise ConfigError(f"YuE2 paired bundle {branch.upper()} runtime identity differs")
        settings = _pair_lora(settings_by_branch[branch], branch)
        lora = _pair_lora(member_metadata.get("lora"), branch)
        if lora.get("rank") != settings.get("rank") or lora.get("alpha") != settings.get("alpha"):
            raise ConfigError(f"YuE2 paired bundle {branch.upper()} rank/alpha metadata differs")
        targets = settings.get("target_modules")
        if (not isinstance(targets, list) or not targets
                or any(target not in ATTENTION_PROJECTIONS + MLP_PROJECTIONS for target in targets)
                or member_metadata.get("lora_targets") != targets):
            raise ConfigError(f"YuE2 paired bundle {branch.upper()} target metadata differs")
        if dialects[branch] != member_metadata["dialect"]:
            raise ConfigError(f"YuE2 paired bundle {branch.upper()} dialect metadata differs")
        if stages[branch] != member_metadata:
            raise ConfigError(f"YuE2 paired bundle {branch.upper()} stage provenance differs")
        result.append((branch, member_path, member_metadata))
    return result


def lora_projections(config):
    projections = list(config.lora.target_modules or ATTENTION_PROJECTIONS)
    if any(item not in ATTENTION_PROJECTIONS + MLP_PROJECTIONS for item in projections):
        raise ConfigError("YuE2 LoRA targets must be q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, or down_proj")
    return sorted(set(projections))


def target_modules(model, config):
    """AR/NAR attention and, when requested, MLP projections of the objective's branches."""
    objective = config.yue2.objective
    branches = {
        "acoustic": ("nar",), "semantic": ("ar",),
        "joint": ("ar", "nar"), "paired": ("ar", "nar"),
    }[objective]
    suffixes = []
    for projection in lora_projections(config):
        module = "self_attn" if projection in ATTENTION_PROJECTIONS else "mlp"
        suffixes += [f".{'nar_' if branch == 'nar' else ''}{module}.{projection}" for branch in branches]
    selected = [name for name, _ in model.named_modules() if any(name.endswith(suffix) for suffix in suffixes)]
    if objective == "acoustic":
        # YuE2's two latent projection heads are LoRA projections too.  Using
        # modules_to_save would store full replacements that cannot be scaled.
        selected += [
            name for name, _ in model.named_modules()
            if name.rsplit(".", 1)[-1] in {"vae2llm", "llm2vae"}
        ]
        selected = sorted(set(selected))
    if not selected:
        raise ConfigError("YuE2 LoRA did not match any attention or MLP projections")
    return selected


def attach_adapter(model, config):
    from peft import LoraConfig, get_peft_model

    if config.lora.bias != "none":
        raise ConfigError("YuE2 LoRA requires bias=none to keep the base frozen")
    if music_ar.enabled(config):
        music_ar.inject(model, config, target_modules(model, config))
        return model
    return get_peft_model(model, LoraConfig(
        r=config.lora.rank, lora_alpha=config.lora.alpha,
        lora_dropout=config.lora.dropout, bias="none",
        target_modules=target_modules(model, config),
        modules_to_save=None,
    ))


def save_adapter(model, path, config, *, conditioning, step, epoch, weights, runtime_sha256,
                 realaudio=None, fingerprints=None):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    music_ar.save(model, path, safe_serialization=True)
    realaudio = realaudio or {}
    metadata = {
        "format_version": FORMAT_VERSION, "backend": "yue2", "source_revision": SOURCE_REVISION,
        "adapter_kind": "single",
        "dialect": "arrietty-native-v1" if hasattr(model, "_music_adapter") else "peft-lora-v1",
        "adapter_branch": {
            "semantic": "ar", "acoustic": "nar", "joint": "joint",
        }.get(config.yue2.objective, "joint"),
        "objective": config.yue2.objective, "conditioning": conditioning,
        "cot": config.yue2.cot, "train_on_score": config.yue2.train_on_score,
        "ar_loss_weight": float(getattr(config.yue2, "ar_loss_weight", 1.0)),
        "nar_loss_weight": float(getattr(config.yue2, "nar_loss_weight", 1.0)),
        "score_dropout": float(getattr(config.yue2, "score_dropout", 0.0)),
        "ar_kl_weight": float(getattr(config.yue2, "ar_kl_weight", 0.0)),
        "acoustic_window_frames": int(getattr(config.yue2, "acoustic_window_frames", 0)),
        "nar_timestep_sampler": str(getattr(config.yue2, "nar_timestep_sampler", "auto")),
        "projection_learning_rate": float(getattr(config.yue2, "projection_learning_rate", 2e-5)),
        "max_train_steps": int(getattr(config.yue2, "max_train_steps", 0)),
        "lora": {
            "rank": int(getattr(config.lora, "rank", 0)),
            "alpha": int(getattr(config.lora, "alpha", 0)),
            "dropout": float(getattr(config.lora, "dropout", 0.0)),
            "bias": str(getattr(config.lora, "bias", "none")),
            "learning_rate": float(getattr(config.trainer, "learning_rate", 0.0)),
            "projection_format": "lora",
        },
        "lora_targets": lora_projections(config),
        "semantic_encoder": realaudio.get("semantic_encoder"),
        "nar_companion": realaudio.get("nar_companion"),
        "regularizer": realaudio.get("regularizer"),
        "weights": weights, "runtime_sha256": runtime_sha256,
        "step": step, "epoch": epoch,
        **(fingerprints or {}),
    }
    (path / "arrietty_adapter.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def save_paired_bundle(path, config, *, weights, runtime_sha256, ar_member="ar_adapter",
                       nar_member="nar_adapter"):
    """Write the strict, portable manifest joining independently trained adapters."""
    path = Path(path).resolve()
    ar_path, ar_metadata = _bundle_member(path, ar_member, "ar")
    nar_path, nar_metadata = _bundle_member(path, nar_member, "nar")
    for branch, metadata in (("AR", ar_metadata), ("NAR", nar_metadata)):
        if metadata["weights"] != weights:
            raise ConfigError(f"YuE2 paired {branch} checkpoint identities differ")
        if metadata["runtime_sha256"] != runtime_sha256:
            raise ConfigError(f"YuE2 paired {branch} runtime identity differs")
        key = branch.lower()
        expected_targets = sorted(set(getattr(config.yue2, f"{key}_target_modules")))
        expected_rank = int(getattr(config.yue2, f"{key}_rank"))
        expected_alpha = int(getattr(config.yue2, f"{key}_alpha"))
        if metadata.get("lora_targets") != expected_targets:
            raise ConfigError(f"YuE2 paired {branch} targets differ from paired settings")
        lora = _pair_lora(metadata.get("lora"), branch)
        if lora["rank"] != expected_rank:
            raise ConfigError(f"YuE2 paired {branch} rank differs from paired settings")
        if lora["alpha"] != expected_alpha:
            raise ConfigError(f"YuE2 paired {branch} alpha differs from paired settings")
    metadata = {
        "format_version": FORMAT_VERSION, "backend": "yue2", "source_revision": SOURCE_REVISION,
        "adapter_kind": PAIRED_ADAPTER_KIND, "objective": "paired", "conditioning": "semantic",
        "adapters": {"ar": str(ar_path.relative_to(path)), "nar": str(nar_path.relative_to(path))},
        "stages": {"ar": ar_metadata, "nar": nar_metadata},
        "settings": {
            branch: {
                "rank": int(getattr(config.yue2, f"{branch}_rank")),
                "alpha": int(getattr(config.yue2, f"{branch}_alpha")),
                "learning_rate": float(getattr(config.yue2, f"{branch}_learning_rate")),
                "steps": int(getattr(config.yue2, f"{branch}_steps")),
                "scale": float(getattr(config.yue2, f"{branch}_scale", 1.0)),
                "target_modules": sorted(set(getattr(
                    config.yue2, f"{branch}_target_modules",
                ))),
                "manifest_csv": str(getattr(config.yue2, f"{branch}_manifest_csv", None) or ""),
            }
            for branch in ("ar", "nar")
        },
        "weights": weights, "runtime_sha256": runtime_sha256,
        "dialects": {"ar": ar_metadata.get("dialect"), "nar": nar_metadata.get("dialect")},
    }
    (path / "arrietty_adapter.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata
