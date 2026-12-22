from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

from arrietty.training.funmusic_compat import install_attention_compat


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run official FunMusic inference with an optional PEFT LoRA adapter.")
    parser.add_argument("--vendor-repo", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--prompt-data", required=True)
    parser.add_argument("--llm-model", required=True)
    parser.add_argument("--flow-model", required=True)
    parser.add_argument("--music-tokenizer", required=True)
    parser.add_argument("--wavtokenizer", required=True)
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--result-dir", required=True)
    parser.add_argument("--duration-seconds", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-sample-rate", type=int, choices=(24000, 48000), default=48000)
    parser.add_argument("--fast", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    import numpy as np
    import torch

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    vendor = Path(args.vendor_repo).resolve()
    matcha = vendor / "third_party" / "Matcha-TTS"
    for source in (vendor, matcha):
        if str(source) not in sys.path:
            sys.path.insert(0, str(source))
    install_attention_compat()

    if args.adapter_path:
        from peft import PeftModel
        from inspiremusic.cli.model import InspireMusicModel

        original_load = InspireMusicModel.load

        def load_with_adapter(self, llm_model, flow_model, hift_model, wavtokenizer_model):
            original_load(self, llm_model, flow_model, hift_model, wavtokenizer_model)
            self.llm.llm.model = PeftModel.from_pretrained(self.llm.llm.model, args.adapter_path)
            self.llm.eval()

        InspireMusicModel.load = load_with_adapter
    sys.argv = [
        "inspiremusic.bin.inference",
        "--task", "text-to-music",
        "--config", args.config,
        "--prompt_data", args.prompt_data,
        "--llm_model", args.llm_model,
        "--flow_model", args.flow_model,
        "--music_tokenizer", args.music_tokenizer,
        "--wavtokenizer", args.wavtokenizer,
        "--result_dir", args.result_dir,
        "--max_generate_audio_seconds", str(args.duration_seconds),
        "--output_sample_rate", str(args.output_sample_rate),
        "--dtype", "bf16",
        "--chorus", "verse",
        "--gpu", "0",
    ]
    if args.fast:
        sys.argv.append("--fast")
    from inspiremusic.bin.inference import main as upstream_main

    upstream_main()


if __name__ == "__main__":
    main()
