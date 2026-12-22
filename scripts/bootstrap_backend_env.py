#!/usr/bin/env python
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


_LOCK_DIRECTORY = Path(__file__).resolve().parent.parent / "environments"
PROFILES = {path.stem for path in _LOCK_DIRECTORY.glob("*.txt")}


def run(command: list[str], *, cwd: Path, max_jobs: int | None = None) -> None:
    env = None
    if max_jobs is not None:
        import os

        env = dict(os.environ)
        env["MAX_JOBS"] = str(max_jobs)
    subprocess.run(command, cwd=cwd, check=True, env=env)


def locked_requirement(contents: str, distribution: str) -> str:
    prefix = f"{distribution}=="
    return next(line.strip() for line in contents.splitlines() if line.strip().startswith(prefix))


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a backend environment from its tested dependency lock.")
    parser.add_argument("backend", choices=sorted(PROFILES))
    parser.add_argument("--venv", type=Path, required=True)
    parser.add_argument("--python", default=sys.executable, help="Interpreter used to create the environment (for example python3.10).")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    lock = root / "environments" / f"{args.backend}.txt"
    contents = lock.read_text(encoding="utf-8")
    cuda_index = "cu124" if "+cu124" in contents else "cu126"
    commands = [
        [str(args.venv), "<create>"],
        *([["python", "-m", "pip", "install", "pip==23.3.2"]] if args.backend == "muse-decoder" else []),
        *([
            ["python", "-m", "pip", "install", "--extra-index-url", f"https://download.pytorch.org/whl/{cuda_index}", locked_requirement(contents, "torch"), locked_requirement(contents, "packaging"), locked_requirement(contents, "ninja"), locked_requirement(contents, "psutil")],
            ["python", "-m", "pip", "install", "--no-build-isolation", locked_requirement(contents, "flash_attn")],
        ] if args.backend == "funmusic" else []),
        ["python", "-m", "pip", "install", "--extra-index-url", f"https://download.pytorch.org/whl/{cuda_index}", "-r", str(lock)],
        ["python", "-m", "pip", "install", "-e", str(root)],
        ["python", "-m", "pip", "check"],
    ]
    if args.dry_run:
        for command in commands:
            print(" ".join(command))
        return
    subprocess.run([args.python, "-m", "venv", str(args.venv)], cwd=root, check=True)
    python = args.venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    for command in commands[1:]:
        run([str(python), *command[1:]], cwd=root, max_jobs=8 if "flash_attn" in command[-1] else None)


if __name__ == "__main__":
    main()
