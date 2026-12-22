from __future__ import annotations

from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "ElectricAlexis/NotaGen"
REVISION = "46b9f1466410ed702ca2f63d529524f406b7b30d"
FILES = {
    "notagen-small": "weights_notagen_pretrain_p_size_16_p_length_2048_p_layers_12_c_layers_3_h_size_768_lr_0.0002_batch_8.pth",
    "notagen-medium": "weights_notagen_pretrain_p_size_16_p_length_2048_p_layers_16_c_layers_3_h_size_1024_lr_0.0001_batch_4.pth",
    "notagen-large": "weights_notagen_pretrain-finetune_p_size_16_p_length_1024_p_layers_c_layers_6_20_h_size_1280_lr_1e-05_batch_1.pth",
    "notagen-x": "weights_notagenx_p_size_16_p_length_1024_p_layers_20_h_size_1280.pth",
}


def checkpoint_path(root: Path, variant: str) -> Path:
    return root / variant / FILES[variant]


def missing_notagen_checkpoints(root: Path, variant: str) -> list[str]:
    path = checkpoint_path(root, variant)
    return [] if path.is_file() else [str(path.relative_to(root))]


def download_notagen_checkpoints(root: Path, variant: str) -> dict[str, str]:
    target = root / variant; target.mkdir(parents=True, exist_ok=True)
    path = Path(hf_hub_download(repo_id=REPO_ID, revision=REVISION, filename=FILES[variant], local_dir=str(target)))
    return {"variant_dir": str(target), "checkpoint": str(path)}
