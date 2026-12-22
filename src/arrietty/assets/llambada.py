"""Checkpoint provisioning for Llambada.

Three repositories, each pinned by revision and every large file by the sha256 of its LFS
pointer:

* `songgen/Llambada` (Apache-2.0): the semantic and coarse stage transformers, the CLAP
  checkpoint, the CLAP residual quantizer, and the MERT k-means.
* `m-a-p/MERT-v0` (CC-BY-NC-4.0): the semantic tokenizer. Loaded as a plain `HubertModel`,
  as upstream does; the loader requires all 211 tensors with nothing missing.
* `FacebookAI/roberta-base` (MIT): the CLAP text branch is built from `roberta-base` before the
  CLAP checkpoint overwrites it; the vendored code names it without a revision, so the runtime
  maps that name to this pinned copy.

`kmeans.joblib` is a pickle. It is loaded exactly once, here, after its digest is verified -
its stream references only numpy, joblib's array wrapper and sklearn's MiniBatchKMeans - and
its 1024 centroids are saved as a tensor. The runtime reads that tensor and never unpickles.
EnCodec 24 kHz is fetched by the `encodec` package itself, with torch.hub's hash check.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from huggingface_hub import hf_hub_download

LLAMBADA = ("songgen/Llambada", "32f2e3e681da9353ae5bddd25722289b77929594")
MERT = ("m-a-p/MERT-v0", "9e3f6eac50656731ffdcd18b1b3ed0ad6040f9b3")
ROBERTA = ("FacebookAI/roberta-base", "e2da8e2f811d1448a5b465c236feacd80ffbac7b")

SEMANTIC_CHECKPOINT = "llambada.transformer.77000.pt"
COARSE_CHECKPOINT = "coarse.transformer.17400.pt"
RVQ_CHECKPOINT = "clap.rvq.950_no_fusion.pt"
CLAP_CHECKPOINT = "630k-audioset-best.pt"
KMEANS_JOBLIB = "kmeans.joblib"
KMEANS_CENTERS = "kmeans_centers.pt"

# name -> (bytes, sha256); None pins only by revision (small text files).
LLAMBADA_FILES = {
    SEMANTIC_CHECKPOINT: (499_689_610, "c00477475f45bbec6411efeee8cadc9ae8bbcb9b78158c507ccd27a63b9a5cc5"),
    COARSE_CHECKPOINT: (291_175_404, "b6c20e25ba0c5b81b778bcf408714b9b0932f2f815a22dadaabc9ce5d4a89b2f"),
    RVQ_CHECKPOINT: (50_398_287, "70fc0fae540e97a535c6bed6d64991c07db95c81d2b35f1efdfeeb8efb60c0e5"),
    CLAP_CHECKPOINT: (1_863_587_645, "8053c9775516af2f4902e1e8281e356cc1bf7a85e8b761908170767b77c3f037"),
    KMEANS_JOBLIB: (3_150_682, "05c23fda5fb32de72cb5d53b2bedda01dca4b0fb554937652d2fc111fdd71df5"),
}
MERT_FILES = {
    "config.json": None,
    "preprocessor_config.json": None,
    "pytorch_model.bin": (377_552_987, "c2a7110e46198f9a5c0b2e7db7722ed6ee340eaf77760326c46a5e855f15030d"),
}
ROBERTA_FILES = {
    "config.json": None,
    "vocab.json": None,
    "merges.txt": None,
    "tokenizer_config.json": None,
    "model.safetensors": (498_818_054, "5bde1d28afb363d0103324efeb5afc8b2b397fe5e04beabb9b1ef355255ade81"),
}

# The `encodec` package fetches `encodec_24khz-d7cc33bc.th` from dl.fbaipublicfiles.com, which
# is unavailable from the configured release source. The official Transformers
# port is used instead for the released coarse stage.
ENCODEC = ("facebook/encodec_24khz", "c1dbe2ae3f1de713481a3b3e7c47f357092ee040")
ENCODEC_FILES = {
    "config.json": None,
    "model.safetensors": (93_119_608, "37a7cb100f71a29e6c1d815aca8666a1d7ea8885ebe44c306c751a5103559d57"),
}

VARIANT_DIRS = {"llambada-v0.1": "llambada-v0.1"}


def variant_dir(root: Path, variant: str) -> Path:
    return root / VARIANT_DIRS[variant]


def mert_dir(root: Path) -> Path:
    return root / "mert-v0"


def roberta_dir(root: Path) -> Path:
    return root / "roberta-base"


def encodec_dir(root: Path) -> Path:
    return root / "encodec-24khz"


def _targets(root: Path, variant: str) -> list[tuple[Path, str, dict]]:
    return [(variant_dir(root, variant), "llambada", LLAMBADA_FILES), (mert_dir(root), "mert", MERT_FILES),
            (roberta_dir(root), "roberta", ROBERTA_FILES), (encodec_dir(root), "encodec", ENCODEC_FILES)]


def missing_llambada_checkpoints(root: Path, variant: str) -> list[str]:
    missing = [f"{label}/{name}" for directory, label, files in _targets(root, variant)
               for name in files if not (directory / name).is_file()]
    for name in (KMEANS_CENTERS, "PROVENANCE.json"):
        if not (variant_dir(root, variant) / name).is_file():
            missing.append(f"llambada/{name}")
    return missing


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _fetch(repo: tuple[str, str], files: dict, target: Path) -> dict[str, str]:
    target.mkdir(parents=True, exist_ok=True)
    verified = {}
    for name, pin in files.items():
        path = Path(hf_hub_download(repo_id=repo[0], revision=repo[1], filename=name, local_dir=str(target)))
        if pin is None:
            continue
        size, sha = pin
        actual_size, actual_sha = path.stat().st_size, _sha256(path)
        if actual_size != size or actual_sha != sha:
            path.unlink()
            raise RuntimeError(f"{repo[0]}/{name} is {actual_size} bytes with sha256 {actual_sha}; "
                               f"the pinned LFS pointer says {size} and {sha}. Removed.")
        verified[name] = actual_sha
    return verified


def convert_kmeans(joblib_path: Path, centers_path: Path) -> int:
    """The one place the k-means pickle is opened; its digest has been verified by then."""
    import joblib
    import torch

    kmeans = joblib.load(str(joblib_path))
    centers = torch.as_tensor(kmeans.cluster_centers_, dtype=torch.float32)
    if centers.ndim != 2 or centers.shape[0] != 1024:
        raise RuntimeError(f"Llambada k-means has centroids of shape {tuple(centers.shape)}; expected (1024, dim)")
    torch.save(centers, str(centers_path))
    return int(centers.shape[1])


def download_llambada_checkpoints(root: Path, variant: str) -> dict[str, str]:
    if variant not in VARIANT_DIRS:
        raise ValueError(f"Unknown Llambada variant: {variant}")
    target = variant_dir(root, variant)
    provenance = {
        "llambada": {"repo_id": LLAMBADA[0], "revision": LLAMBADA[1], "sha256": _fetch(LLAMBADA, LLAMBADA_FILES, target)},
        "mert": {"repo_id": MERT[0], "revision": MERT[1], "sha256": _fetch(MERT, MERT_FILES, mert_dir(root)),
                 "terms": "CC-BY-NC-4.0"},
        "roberta": {"repo_id": ROBERTA[0], "revision": ROBERTA[1], "sha256": _fetch(ROBERTA, ROBERTA_FILES, roberta_dir(root))},
        "encodec": {"repo_id": ENCODEC[0], "revision": ENCODEC[1], "sha256": _fetch(ENCODEC, ENCODEC_FILES, encodec_dir(root)),
                    "note": "Transformers port; the encodec package's own checkpoint host is unreachable"},
    }
    provenance["kmeans_centroid_dim"] = convert_kmeans(target / KMEANS_JOBLIB, target / KMEANS_CENTERS)
    (target / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return {"variant_dir": str(target), "repo_id": LLAMBADA[0], "revision": LLAMBADA[1]}
