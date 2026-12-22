from __future__ import annotations

import importlib
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "VersBand"


def _configured_model_targets(value: object) -> set[str]:
    if isinstance(value, dict):
        targets = {value["target"]} if isinstance(value.get("target"), str) else set()
        for child in value.values():
            targets.update(_configured_model_targets(child))
        return targets
    if isinstance(value, list):
        targets: set[str] = set()
        for child in value:
            targets.update(_configured_model_targets(child))
        return targets
    return set()


def test_active_versband_model_targets_have_a_complete_import_closure() -> None:
    from arrietty.training.versband_runtime import source_context

    targets: set[str] = set()
    for name in ("ae_accomp.yaml", "vocal2music.yaml"):
        config = yaml.safe_load((VENDOR / "configs" / name).read_text(encoding="utf-8"))
        targets.update(_configured_model_targets(config["model"]))

    assert {
        "ldm.models.autoencoder1d.AutoencoderKL",
        "ldm.models.diffusion.cfm1_audio.CFM",
        "ldm.modules.diffusionmodules.vocal2music_moe.TxtFlagLargeImprovedDiTV2",
        "ldm.modules.encoders.modules.FrozenTextVocalEmbedder",
        "ldm.modules.losses_audio.contperceptual.LPAPSWithDiscriminator",
    } <= targets

    with source_context(VENDOR):
        for target in sorted(targets):
            module_name, attribute = target.rsplit(".", 1)
            assert getattr(importlib.import_module(module_name), attribute) is not None

        # T5Tokenizer loads SentencePiece only when the configured encoder is
        # constructed, which this import-only regression deliberately avoids.
        for module_name in ("importlib_resources", "sentencepiece", "tokenizers"):
            assert importlib.import_module(module_name) is not None
