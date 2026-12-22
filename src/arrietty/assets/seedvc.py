"""Checkpoint provisioning for Seed-VC.

Six artefacts from four repositories supply a content encoder, a speaker encoder,
a flow-matching decoder, a vocoder, and a timbre perturber used only for training.

They carry three different licences, so the set is listed with each one attached. The
copyleft on the Seed-VC weights is the binding constraint and is recorded again in the
adapter metadata, because that is the artefact a user distributes.
"""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import hf_hub_download

VARIANTS = ("seedvc-xlsr-tiny",)

# (repository, revision, filename, destination, licence, what it is)
COMPONENTS = (
    (
        "Plachta/Seed-VC", "257283f9f41585055e8f858fba4fd044e5caed6e",
        "DiT_uvit_tat_xlsr_ema.pth", "dit.pth", "GPL-3.0",
        "the flow-matching decoder and length regulator",
    ),
    (
        # Upstream takes the vocoder from CosyVoice, not from the Seed-VC repository -
        # which also carries a `hift.pt`. They are not assumed to be the same file:
        # this is the one `train.py` loads, and it is loaded strictly, so a substitution
        # would fail rather than degrade quietly.
        "FunAudioLLM/CosyVoice-300M", "24c40509c3c5ea6fe06b5f8790ff99e3714a6bee",
        "hift.pt", "hift.pt", "Apache-2.0", "the vocoder",
    ),
    (
        "Plachta/Seed-VC", "257283f9f41585055e8f858fba4fd044e5caed6e",
        "se_db.pt", "se_db.pt", "GPL-3.0",
        "a bank of reference speaker embeddings, used only to perturb timbre in training",
    ),
    (
        "funasr/campplus", "e4b6ede7ce16997aff4ae69fbca1f0175e2afede",
        "campplus_cn_common.bin", "campplus_cn_common.bin", "Apache-2.0",
        "the speaker encoder",
    ),
    (
        "myshell-ai/OpenVoiceV2", "f36e7edfe1684461a8343844af60babc2efbb727",
        "converter/checkpoint.pth", "openvoice_converter.pth", "MIT",
        "the timbre perturber, used only in training",
    ),
    (
        "myshell-ai/OpenVoiceV2", "f36e7edfe1684461a8343844af60babc2efbb727",
        "converter/config.json", "openvoice_converter.json", "MIT",
        "its configuration",
    ),
)

FILES = tuple(destination for _repo, _rev, _name, destination, _lic, _what in COMPONENTS)

# `facebook/wav2vec2-xls-r-300m` is fetched by transformers on first use, like every
# other Hub model Arrietty does not pin a file list for.
CONTENT_ENCODER = "facebook/wav2vec2-xls-r-300m"

VARIANT_DIRS = {variant: variant for variant in VARIANTS}


def variant_dir(root: Path, variant: str) -> Path:
    return root / VARIANT_DIRS[variant]


def licences() -> dict[str, str]:
    """Which terms apply to which artefact, for the adapter metadata and the docs."""
    return {
        destination: licence
        for _repo, _rev, _name, destination, licence, _what in COMPONENTS
    }


def missing_seedvc_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    return [name for name in FILES if not (target / name).is_file()]


def download_seedvc_checkpoints(root: Path, variant: str) -> dict[str, str]:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown Seed-VC variant: {variant}")
    target = variant_dir(root, variant)
    target.mkdir(parents=True, exist_ok=True)
    for repo, revision, name, destination, _licence, _what in COMPONENTS:
        path = target / destination
        if path.is_file():
            continue
        source = hf_hub_download(repo_id=repo, revision=revision, filename=name)
        path.write_bytes(Path(source).read_bytes())
    return {
        "variant_dir": str(target),
        "components": str(len(COMPONENTS)),
        "content_encoder": CONTENT_ENCODER,
        "terms": (
            "GPL-3.0 decoder; Apache-2.0 vocoder and speaker encoder; MIT timbre "
            "perturber. The GPL-3.0 decoder is the binding term for a distributed "
            "adapter."
        ),
    }
