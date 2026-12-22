from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download, snapshot_download


MUSE_ASSETS = {
    "mucodec.pt": Path("ckpt/mucodec.pt"),
    "muq.pt": Path("muq_dev/muq.pt"),
    "audioldm_48k.pth": Path("tools/audioldm_48k.pth"),
}

YUE_XCODEC_REVISION = "fe781a67815ab47b4a3a5fce1e8d0a692da7e4e5"
YUE_XCODEC_WEIGHTS = (
    "final_ckpt/ckpt_00360000.pth",
    "decoders/decoder_131000.pth",
    "decoders/decoder_151000.pth",
    "semantic_ckpts/hf_1_325000/pytorch_model.bin",
)


def download_runtime_assets(config: Any) -> dict[str, str]:
    backend = config.trainer.backend
    downloaded: dict[str, str] = {}
    if backend == "muse" and config.muse.mucodec_repo is not None:
        root = config.muse.mucodec_repo
        for remote_name, relative in MUSE_ASSETS.items():
            target = root / relative
            if target.is_file():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            cached = Path(hf_hub_download(repo_id="yaoxunxu/mucodec", filename=remote_name))
            shutil.copy2(cached, target)
            downloaded[remote_name] = str(target)
    elif backend == "yue" and config.trainer.vendor_repo is not None:
        target = config.trainer.vendor_repo / "inference" / "xcodec_mini_infer"
        if not (target / "models" / "soundstream_hubert_new.py").is_file():
            raise RuntimeError("YuE codec source is missing from the application; reinstall a complete release.")
        missing = [name for name in YUE_XCODEC_WEIGHTS if not (target / name).is_file()]
        if missing:
            snapshot_download(
                repo_id="m-a-p/xcodec_mini_infer", revision=YUE_XCODEC_REVISION,
                local_dir=str(target), allow_patterns=missing,
            )
            downloaded["xcodec_mini_infer"] = str(target)
    elif backend == "shao" and (
        config.run_mode == "generate" or config.trainer.sample_every_n_epochs > 0
    ):
        from arrietty.checkpoints import SHAO_REPO, expected_variant_dir

        target = expected_variant_dir(
            config.trainer.checkpoints_dir, config.trainer.model_variant, backend="shao"
        )
        metadata = target / "superresolution" / "iter_0010000" / ".metadata"
        if not metadata.is_file():
            snapshot_download(
                repo_id=SHAO_REPO,
                local_dir=str(target),
                allow_patterns=["superresolution/**"],
            )
            downloaded["superresolution"] = str(target / "superresolution")
    return downloaded
