"""Checkpoint provisioning for FreeSVC.

Every artefact is checked against its pinned size and sha256 before it is read, and every pickle loads weights-only:

* **The FreeSVC release**, `alefiury/free-svc` `G_00014_0225000.pth` (CC BY-NC-SA 4.0 per the model card): the whole
  synthesiser. Its AdamW state pickles OmegaConf `ListConfig` betas; those classes resolve to inert stand-ins that only
  record their state, so nothing from `omegaconf` runs. Kept, as safetensors: the prior encoder, posterior encoder,
  flow and decoder; the release's copy of ECAPA2 (its parameters are ECAPA2's own, its BatchNorm statistics moved during
  FreeSVC's training); and its copy of SPIN, renamed from s3prl/fairseq HuBERT names onto `transformers`' `HubertModel`.
* **ECAPA2**, `Jenthe/ECAPA2` `ecapa2.pt` (CC BY-NC 4.0 per the model card), a TorchScript archive (no pickled Python
  objects): the architecture the release's speaker-encoder tensors load into.

Not provisioned: `spin.ckpt` (the same tensors as the release's copy, max |diff| 0, in a Lightning checkpoint that also
pickles a `WandbLogger`), `rmvpe.pt` (RMVPE weights, which carry no licence; harvest replaces them), the repository's
yaml copies on the Hub (identical to the vendored ones but for a final newline), and FreeVC's `D-freevc-24.pth`.
"""

from __future__ import annotations

import collections
import hashlib
import json
import re
import shutil
import typing
from pathlib import Path

CODE = ("freds0/free-svc", "79fb57361287c52fa1b7900517a98e40a241d3d3")
MODEL_REPO = ("alefiury/free-svc", "ab1387ccbe1ed5e44187fd0f06ea52a882917ebd")
ECAPA_REPO = ("Jenthe/ECAPA2", "207cb6d137c671a12ba820ebec3b719549b06c0f")

MODEL_PIN = ("G_00014_0225000.pth", 861_739_692, "0a132e8cb7656b69064fc705c65daf79cda76be1e435de5a6cb6126802f84b1e")
ECAPA_PIN = ("ecapa2.pt", 108_895_613, "9b12f6bfdb641297eb7a8c04993d0a62944586e4a1db52cc2ba86aec08980570")

SYNTHESIZER_SAFETENSORS = "freesvc_synthesizer.safetensors"
SPEAKER_SAFETENSORS = "freesvc_ecapa2.safetensors"
CONTENT_SAFETENSORS = "freesvc_spin_hubert.safetensors"
CONTENT_CONFIG = "freesvc_spin_hubert_config.json"
ECAPA_TORCHSCRIPT = "ecapa2.pt"
VARIANT_DIRS = {"freesvc-g-0225000": "freesvc-g-0225000"}
FILES = (SYNTHESIZER_SAFETENSORS, SPEAKER_SAFETENSORS, CONTENT_SAFETENSORS, CONTENT_CONFIG, ECAPA_TORCHSCRIPT, "PROVENANCE.json")

SYNTHESIZER_PARTS = ("enc_p", "enc_q", "flow", "dec")
SPEAKER_PREFIX = "speaker_encoder.speaker_encoder."
CONTENT_PREFIX = "c_model.model.encoder.model."
SPIN_TRAINING_PREFIXES = ("c_model.model.pred_head.", "c_model.model.loss_module.")
# SPIN's HuBERT (s3prl, fairseq layout) as `transformers` builds it. Dropout rates are s3prl's hubert_base_ls960 model_cfg
# (dropout 0.1, attention 0.1, activation 0.0, dropout_input 0.1) with SPIN's layerdrop of 0; upstream runs this encoder in
# train mode during training, so they matter there. No time masking: SPIN's `masking` is off.
HUBERT_OVERRIDES = {"hidden_dropout": 0.1, "attention_dropout": 0.1, "activation_dropout": 0.0, "feat_proj_dropout": 0.1,
                    "layerdrop": 0.0, "mask_time_prob": 0.0, "mask_feature_prob": 0.0}


def variant_dir(root: Path, variant: str) -> Path:
    return Path(root) / VARIANT_DIRS[variant]


def missing_freesvc_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    return [name for name in FILES if not (target / name).is_file()]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _check(path: Path, size: int, sha: str, label: str) -> str:
    actual_size, actual = path.stat().st_size, _sha256(path)
    if actual_size != size or actual != sha:
        path.unlink()
        raise RuntimeError(f"{label} is {actual_size} bytes with sha256 {actual}; the pinned file is {size} and {sha}.")
    return actual


def _stand_in(module: str, name: str) -> type:
    class StandIn:
        def __setstate__(self, state):
            self.state = state

    StandIn.__module__, StandIn.__qualname__, StandIn.__name__ = module, name, name
    return StandIn


# the only globals `get_unsafe_globals_in_checkpoint` reports for the release, all inside the pickled AdamW param groups
OMEGACONF_STAND_INS = (
    ("omegaconf.base", "ContainerMetadata"),
    ("omegaconf.base", "Metadata"),
    ("omegaconf.base", "Node"),
    ("omegaconf.base", "Box"),
    ("omegaconf.base", "UnionNode"),
    ("omegaconf.listconfig", "ListConfig"),
    ("omegaconf.dictconfig", "DictConfig"),
    ("omegaconf.nodes", "AnyNode"),
    ("omegaconf.nodes", "ValueNode"),
    ("omegaconf.nodes", "StringNode"),
    ("omegaconf.nodes", "IntegerNode"),
    ("omegaconf.nodes", "FloatNode"),
    ("omegaconf.nodes", "BooleanNode"),
    ("omegaconf.nodes", "EnumNode"),
    ("omegaconf.nodes", "InterpolationResultNode"),
)


def _safe_defaultdict(*_args: object, **_kwargs: object) -> dict:
    """Return a plain dict so PyTorch 2.7+ WeightsUnpickler accepts SETITEM on pickled AdamW state."""
    return {}


def load_release(path: Path) -> dict:
    """The release pickle, weights-only; OmegaConf objects become inert stand-ins."""
    import torch

    allowed = [_stand_in(module, name) for module, name in OMEGACONF_STAND_INS] + [
        int, list, dict, set, tuple,
        (_safe_defaultdict, "collections.defaultdict"),
        collections.OrderedDict, typing.Any,
    ]
    with torch.serialization.safe_globals(allowed):
        return torch.load(str(path), map_location="cpu", weights_only=True)


def hubert_name(key: str) -> str | None:
    """A fairseq/s3prl HuBERT tensor name as `transformers.HubertModel` names it; None for the pre-training label table."""
    if key == "label_embs_concat" or key == "mask_emb":
        return None
    match = re.match(r"feature_extractor\.conv_layers\.(\d+)\.0\.weight$", key)
    if match:
        return f"feature_extractor.conv_layers.{match[1]}.conv.weight"
    match = re.match(r"feature_extractor\.conv_layers\.0\.2\.(weight|bias)$", key)
    if match:
        return f"feature_extractor.conv_layers.0.layer_norm.{match[1]}"
    if key.startswith("post_extract_proj."):
        return "feature_projection.projection." + key.rsplit(".", 1)[1]
    if key.startswith("layer_norm."):
        return "feature_projection.layer_norm." + key.rsplit(".", 1)[1]
    positional = {"encoder.pos_conv.0.weight_g": "encoder.pos_conv_embed.conv.parametrizations.weight.original0",
                  "encoder.pos_conv.0.weight_v": "encoder.pos_conv_embed.conv.parametrizations.weight.original1",
                  "encoder.pos_conv.0.bias": "encoder.pos_conv_embed.conv.bias"}
    if key in positional:
        return positional[key]
    if key.startswith("encoder.layer_norm."):
        return key
    match = re.match(r"encoder\.layers\.(\d+)\.(.+)$", key)
    if match:
        rest = (match[2].replace("self_attn_layer_norm", "layer_norm").replace("self_attn.", "attention.")
                .replace("fc1.", "feed_forward.intermediate_dense.").replace("fc2.", "feed_forward.output_dense."))
        return f"encoder.layers.{match[1]}.{rest}"
    raise KeyError(f"Unexpected SPIN tensor {key}")


def split_release(state: dict) -> tuple[dict, dict, dict, list[str]]:
    """(synthesiser tensors, ECAPA2 tensors without their prefix, SPIN tensors in transformers names, dropped names)."""
    synthesizer, speaker, content, dropped = {}, {}, {}, []
    for key, value in state.items():
        if key.split(".")[0] in SYNTHESIZER_PARTS:
            synthesizer[key] = value
        elif key.startswith(SPEAKER_PREFIX):
            speaker[key[len(SPEAKER_PREFIX):]] = value
        elif key.startswith(CONTENT_PREFIX):
            name = hubert_name(key[len(CONTENT_PREFIX):])
            if name is None:
                dropped.append(key)
            else:
                content[name] = value
        elif key.startswith(SPIN_TRAINING_PREFIXES):
            dropped.append(key)  # SPIN's prediction head and SwAV codebook: its own training objective, unused by FreeSVC
        else:
            raise RuntimeError(f"FreeSVC release has an unexpected tensor {key}")
    return synthesizer, speaker, content, dropped


def _save(tensors: dict, output: Path, source: str) -> int:
    from safetensors.torch import save_file

    save_file({name: value.detach().clone().contiguous() for name, value in tensors.items()}, str(output), metadata={"source": source})
    return len(tensors)


def _hub(repo: tuple[str, str], pin: tuple[str, int, str], staging: Path) -> tuple[Path, str]:
    from huggingface_hub import hf_hub_download

    name, size, sha = pin
    path = Path(hf_hub_download(repo_id=repo[0], revision=repo[1], filename=name, local_dir=str(staging)))
    return path, _check(path, size, sha, f"{repo[0]}/{name}")


def download_freesvc_checkpoints(root: Path, variant: str) -> dict[str, str]:
    import torch
    from transformers import HubertConfig

    if variant not in VARIANT_DIRS:
        raise ValueError(f"Unknown FreeSVC variant: {variant}")
    target = variant_dir(root, variant)
    staging = target / "staging"
    staging.mkdir(parents=True, exist_ok=True)

    path, sha = _hub(MODEL_REPO, MODEL_PIN, staging)
    release = load_release(path)
    synthesizer, speaker, content, dropped = split_release(release["model"])
    source = f"{MODEL_REPO[0]}@{MODEL_REPO[1]} {MODEL_PIN[0]} sha256 {sha}"
    provenance: dict[str, dict] = {"freesvc": {
        "repo": MODEL_REPO[0], "revision": MODEL_REPO[1], "file": MODEL_PIN[0], "sha256": sha, "epoch": int(release["epoch"]),
        "synthesizer_tensors": _save(synthesizer, target / SYNTHESIZER_SAFETENSORS, source),
        "speaker_tensors": _save(speaker, target / SPEAKER_SAFETENSORS, source),
        "content_tensors": _save(content, target / CONTENT_SAFETENSORS, source), "dropped": dropped,
        "loaded_weights_only": True, "terms": "CC BY-NC-SA 4.0 (model card)"}}
    config = HubertConfig(**HUBERT_OVERRIDES).to_dict()
    config.pop("transformers_version", None)
    (target / CONTENT_CONFIG).write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")
    del release
    path.unlink()

    path, sha = _hub(ECAPA_REPO, ECAPA_PIN, staging)
    shutil.move(str(path), str(target / ECAPA_TORCHSCRIPT))
    pristine = torch.jit.load(str(target / ECAPA_TORCHSCRIPT), map_location="cpu").state_dict()
    if set(pristine) != set(speaker):
        raise RuntimeError("The release's ECAPA2 tensors do not match ECAPA2's TorchScript module")
    differing = sorted(name for name in speaker if not torch.equal(pristine[name], speaker[name]))
    parameters = [name for name in differing if not name.rsplit(".", 1)[1] in ("running_mean", "running_var", "num_batches_tracked")]
    if parameters:
        raise RuntimeError(f"The release's ECAPA2 parameters differ from ECAPA2's own: {parameters[:4]}")
    provenance["ecapa2"] = {"repo": ECAPA_REPO[0], "revision": ECAPA_REPO[1], "file": ECAPA_PIN[0], "sha256": sha, "format": "TorchScript",
                            "release_buffers_differing": len(differing), "release_parameters_differing": 0, "terms": "CC BY-NC 4.0 (model card)"}
    shutil.rmtree(staging)
    provenance["code"] = {"repo": CODE[0], "commit": CODE[1], "terms": "MIT (free-svc LICENSE; FreeVC, VITS and so-vits-svc MIT at the copied commits)"}
    (target / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return {"variant_dir": str(target), "synthesizer_tensors": str(provenance["freesvc"]["synthesizer_tensors"]),
            "speaker_tensors": str(provenance["freesvc"]["speaker_tensors"]), "content_tensors": str(provenance["freesvc"]["content_tensors"])}
