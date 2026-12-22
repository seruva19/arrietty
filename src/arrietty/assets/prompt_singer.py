"""Checkpoint provisioning for Prompt-Singer.

The authors' Hugging Face repository `Cyanbox/Prompt-Singer` (card licence tag MIT; the card itself is empty), pinned by
revision and every file by size and digest. Four checkpoints are needed, each reduced to what runs:

* `prompt-singer-flant5-large-finetuned/checkpoint_last.pt` - fairseq training state; its `model` (443.7 M float32
  parameters, 166 tensors) is kept, the optimiser state is not.
* `flant5-large-finetuned/checkpoint-40000/pytorch_model.bin` - the authors' fine-tuned FLAN-T5-large (Apache-2.0 base);
  only the encoder and the shared embedding are kept, with its sentencepiece model and configs, as a local Transformers
  directory.
* `codec/ckpt_01135000.pth` and `codec/config.yaml` - the 16 kHz SoundStream; only `codec_model`'s encoder and quantiser
  are kept (the decoder and discriminator are never used: the vocoder renders the codes). The file pickles OmegaConf
  objects, so it is read by an unpickler that admits only tensor storage and plain containers, after its digest matches.
* `vocoder_24k/g_00885000` and `config.json` - the BigVGAN unit vocoder's `generator`.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import shutil
from pathlib import Path
from typing import Any

REPO = ("Cyanbox/Prompt-Singer", "4a9ad215081865e168df26ea4a54cc78e87378a6")
CODE = ("cyanbx/Prompt-Singer", "14816cda5aae948cf0f84bd9f5b19b7189154666")
LM = ("prompt-singer-flant5-large-finetuned/checkpoint_last.pt", 5_324_119_048, "69b23f208c842800b2312b81ff7f6c71bc829269515d603505a3b15d9da50f62")
T5_WEIGHTS = ("flant5-large-finetuned/checkpoint-40000/pytorch_model.bin", 3_132_793_669, "e3bfdee4fd607dbf15bc2c88ccf40cabf53b1ba99592314b0105b19e6165963f")
T5_FILES = (
    ("flant5-large-finetuned/checkpoint-40000/config.json", 828, "5368d6a085a7ba6d6e51514cec780489469db7cc9386e5a17c110836b046dc04"),
    ("flant5-large-finetuned/checkpoint-40000/spiece.model", 791_656, "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86"),
    ("flant5-large-finetuned/checkpoint-40000/tokenizer_config.json", 2_367, "27c113258803c4e8a0f9ef7245cc773d28f5a39c0b8a266950b91b9cb39768b9"),
    ("flant5-large-finetuned/checkpoint-40000/special_tokens_map.json", 2_201, "5c87151ef0f72a99d1f766a4c418bd2a1f90aaa30a8e22fe5eca9641daebb64f"),
)
CODEC = ("codec/ckpt_01135000.pth", 291_809_077, "52b341c9dc01b019d126d56858261812ae8c0f92a7497d6842057bbef4ff7697")
CODEC_CONFIG_PIN = ("codec/config.yaml", 2_778, "85a37659b7607ce04a544aa39950a5fde628bd26f978cc3e67869f186dfb9069")
VOCODER = ("vocoder_24k/g_00885000", 502_009_752, "c544a3cddac5416aadcb93c0f041778e59f6f80cafe29800363fbd95e628a145")
VOCODER_CONFIG_PIN = ("vocoder_24k/config.json", 1_109, "7412d3a1cde8bf8c8bbe1624c55f8c4ce09f736966f2d3f5390667ee9dc4df77")

LM_SAFETENSORS = "acoustic_lm.safetensors"
CODEC_SAFETENSORS = "codec_encoder.safetensors"
CODEC_CONFIG = "codec_config.yaml"
VOCODER_SAFETENSORS = "vocoder.safetensors"
VOCODER_CONFIG = "vocoder_config.json"
TEXT_ENCODER_DIR = "flan_t5_encoder"
VARIANT_DIRS = {"prompt-singer-flant5-large": "prompt-singer-flant5-large"}
FILES = (LM_SAFETENSORS, CODEC_SAFETENSORS, CODEC_CONFIG, VOCODER_SAFETENSORS, VOCODER_CONFIG, f"{TEXT_ENCODER_DIR}/model.safetensors",
         f"{TEXT_ENCODER_DIR}/spiece.model", "PROVENANCE.json")
LM_PARAMETERS = 443_667_456


def variant_dir(root: Path, variant: str) -> Path:
    return Path(root) / VARIANT_DIRS[variant]


def missing_prompt_singer_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    return [name for name in FILES if not (target / name).is_file()]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _fetch(pin: tuple[str, int, str]) -> Path:
    from huggingface_hub import hf_hub_download

    name, size, sha = pin
    path = Path(hf_hub_download(repo_id=REPO[0], revision=REPO[1], filename=name))
    actual_size, actual = path.stat().st_size, _sha256(path)
    if actual_size != size or actual != sha:
        raise RuntimeError(f"{REPO[0]}/{name} is {actual_size} bytes with sha256 {actual}; the pinned file is {size} and {sha}.")
    return path


class _TensorsOnly(pickle.Unpickler):
    """Admits torch's tensor rebuilding and plain containers; every other global becomes an inert placeholder."""

    ALLOWED = {("collections", "OrderedDict"), ("torch._utils", "_rebuild_tensor_v2"), ("torch._utils", "_rebuild_parameter")}

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) in self.ALLOWED or (module == "torch" and name.endswith("Storage")):
            return super().find_class(module, name)
        return type(f"Placeholder[{module}.{name}]", (_Placeholder,), {})


class _Placeholder:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __setstate__(self, state: Any) -> None:
        pass

    def __setitem__(self, key: Any, value: Any) -> None:
        pass

    def append(self, value: Any) -> None:
        pass

    def extend(self, values: Any) -> None:
        pass


def _load_tensors_only(path: Path) -> Any:
    import types

    import torch

    module = types.ModuleType("arrietty_tensors_only_pickle")
    module.Unpickler = _TensorsOnly
    module.load = lambda handle, **kwargs: _TensorsOnly(handle, **kwargs).load()
    return torch.load(str(path), map_location="cpu", weights_only=False, pickle_module=module)


def _save(state: dict, output: Path, source: str) -> int:
    from safetensors.torch import save_file

    tensors = {key: value.detach().clone().contiguous() for key, value in state.items() if hasattr(value, "contiguous")}
    output.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(output), metadata={"source": source})
    return len(tensors)


def _source(pin: tuple[str, int, str]) -> str:
    return f"{REPO[0]}@{REPO[1]} {pin[0]} sha256 {pin[2]}"


def download_prompt_singer_checkpoints(root: Path, variant: str) -> dict[str, str]:
    import torch

    if variant not in VARIANT_DIRS:
        raise ValueError(f"Unknown Prompt-Singer variant: {variant}")
    target = variant_dir(root, variant)
    target.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}

    state = torch.load(str(_fetch(LM)), map_location="cpu", weights_only=True)["model"]
    parameters = sum(v.numel() for v in state.values())
    if parameters != LM_PARAMETERS:
        raise RuntimeError(f"Prompt-Singer's model holds {parameters} parameters; the pinned release holds {LM_PARAMETERS}")
    counts["acoustic_lm"] = _save(state, target / LM_SAFETENSORS, _source(LM))
    del state

    text_dir = target / TEXT_ENCODER_DIR
    state = torch.load(str(_fetch(T5_WEIGHTS)), map_location="cpu", weights_only=True)
    encoder = {k: v for k, v in state.items() if k.startswith(("encoder.", "shared."))}
    counts["text_encoder"] = _save(encoder, text_dir / "model.safetensors", _source(T5_WEIGHTS))
    del state, encoder
    for pin in T5_FILES:
        shutil.copyfile(_fetch(pin), text_dir / Path(pin[0]).name)

    codec = _load_tensors_only(_fetch(CODEC))["codec_model"]
    counts["codec"] = _save({k: v for k, v in codec.items() if k.startswith(("encoder.", "quantizer."))}, target / CODEC_SAFETENSORS, _source(CODEC))
    shutil.copyfile(_fetch(CODEC_CONFIG_PIN), target / CODEC_CONFIG)

    counts["vocoder"] = _save(torch.load(str(_fetch(VOCODER)), map_location="cpu", weights_only=True)["generator"],
                              target / VOCODER_SAFETENSORS, _source(VOCODER))
    shutil.copyfile(_fetch(VOCODER_CONFIG_PIN), target / VOCODER_CONFIG)

    provenance = {
        "repository": {"repo": REPO[0], "revision": REPO[1], "code_commit": CODE[1],
                       "terms": "MIT (card tag); FLAN-T5 base Apache-2.0; trained on Chinese singing corpora"},
        "files": {pin[0]: {"bytes": pin[1], "sha256": pin[2]} for pin in (LM, T5_WEIGHTS, *T5_FILES, CODEC, CODEC_CONFIG_PIN, VOCODER, VOCODER_CONFIG_PIN)},
        "tensors": counts,
    }
    (target / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return {"variant_dir": str(target), **{f"{k}_tensors": str(v) for k, v in counts.items()}}
