"""Convert the pinned AudioX checkpoint inside a caller-provided sandbox."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from arrietty.assets.audiox import convert_audiox_base_checkpoint  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hash-gate and convert the pinned AudioX Base checkpoint.",
        epilog=(
            "SECURITY REQUIREMENT: run this command in a disposable environment "
            "with networking disabled, credentials removed, and no unrelated writable data."
        ),
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--isolated-no-network-no-secrets",
        action="store_true",
        help="Acknowledge that the external execution environment meets the security requirement.",
    )
    args = parser.parse_args()
    if not args.isolated_no_network_no_secrets:
        parser.error("refusing conversion without --isolated-no-network-no-secrets")
    outputs = convert_audiox_base_checkpoint(args.checkpoint, args.output_dir)
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
