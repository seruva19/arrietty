from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import types
from pathlib import Path


def install_decode_only_muq_shim() -> bool:
    if importlib.util.find_spec("fairseq") is not None:
        return False
    import torch

    shim = types.ModuleType("muq_dev.test")
    shim.load_model = lambda **_kwargs: torch.nn.Identity()
    sys.modules["muq_dev.test"] = shim
    return True


def load_mucodec_class(repo: Path):
    install_decode_only_muq_shim()
    source = repo / "generate.py"
    if not source.is_file():
        raise FileNotFoundError(f"MuCodec generate.py not found: {source}")
    spec = importlib.util.spec_from_file_location("arrietty_mucodec_generate", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load MuCodec module: {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MuCodec


def main() -> int:
    parser = argparse.ArgumentParser(description="Decode Muse tokens to a 48 kHz stereo WAV with MuCodec.")
    parser.add_argument("--mucodec-repo", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--duration-seconds", type=float, default=40.96)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    import torch
    import torchaudio

    repo = args.mucodec_repo.resolve()
    tokens_path = args.tokens.resolve()
    output_path = args.output.resolve()
    sys.path.insert(0, str(repo))
    # MuCodec resolves its MuQ user module and auxiliary checkpoints relative
    # to the process cwd, not relative to generate.py.
    previous_cwd = os.getcwd()
    os.chdir(repo)
    try:
        mucodec_type = load_mucodec_class(repo)
        checkpoint = repo / "ckpt" / "mucodec.pt"
        codec = mucodec_type(model_path=str(checkpoint), layer_num=7, load_main_model=True)
        codes = torch.load(tokens_path, map_location="cpu", weights_only=True)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        with torch.inference_mode():
            waveform = codec.code2sound(codes, prompt=None, duration=args.duration_seconds, num_steps=args.steps)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torchaudio.save(str(output_path), waveform.detach().cpu(), 48000)
    finally:
        os.chdir(previous_cwd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
