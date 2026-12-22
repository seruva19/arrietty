from __future__ import annotations

import sys
from pathlib import Path


def runtime_entry_path() -> Path:
    """Return the packaged neutral runtime dispatcher used by subprocesses."""
    return Path(__file__).resolve()


def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit("runtime mode is required")
    mode = sys.argv.pop(1)
    if mode == "compat-script":
        from arrietty.training.musecontrol_compat_entry import main as entry
    elif mode == "musecontrol":
        from arrietty.musecontrol_runner import main as entry
    elif mode == "ace-train":
        from arrietty.training.acestep_train import main as entry
    elif mode == "ace-infer":
        from arrietty.training.acestep_infer import main as entry
    elif mode == "funmusic-train":
        from arrietty.training.funmusic_train import main as entry
    elif mode == "funmusic-infer":
        from arrietty.training.funmusic_infer import main as entry
    elif mode == "muse-train":
        from arrietty.training.muse_train import main as entry
    elif mode == "muse-infer":
        from arrietty.training.muse_infer import main as entry
    elif mode == "muse-decode":
        from arrietty.training.muse_decode import main as entry
    elif mode == "songgen-preprocess":
        from arrietty.training.songgen_preprocess_entry import main as entry
    elif mode == "stable-audio3-train":
        from arrietty.training.stable_audio3_train import main as entry
    elif mode == "yue-infer":
        from arrietty.training.yue_infer import main as entry
    else:
        raise SystemExit(f"unsupported runtime mode: {mode}")
    result = entry()
    return int(result or 0)


if __name__ == "__main__":
    # File-based subprocess entrypoints must use their own installed package or checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    raise SystemExit(main())
