from __future__ import annotations

import re
from pathlib import Path
import os
import hashlib
import shutil
import stat
import subprocess
import tarfile
import tempfile

from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.command.sdist import sdist

_VENDOR_BLOCKED_NAMES = {".env", "credentials", "credentials.json", "cookies", "cookies.sqlite", "login data"}
_VENDOR_BLOCKED_SUFFIXES = {
    ".bin", ".ckpt", ".gguf", ".mp3", ".onnx", ".pb", ".pt", ".pth", ".pyc", ".safetensors", ".wav",
}
_VENDOR_LOCAL_PARTS = {
    ".agents", ".claude", ".codex", ".dev", ".dev-history", ".git", ".git_disabled", ".mypy_cache",
    ".pytest_cache", ".ruff_cache", ".venv", "__pycache__", "node_modules", "venv",
}
_VENDOR_EXCLUDED_PREFIXES = {
    ("vendor", "MLPSinger", "example"), ("vendor", "Shao"), ("vendor", "HQSVC"), ("vendor", "SongEcho"),
    ("vendor", "YingMusicSingerV1"), ("vendor", "Tango"),
}
_RULE_GUIDED_RUNTIME_FILES = {
    "LICENSE", "UPSTREAM_NOTICE.md",
    "LICENSES/CompVis-latent-diffusion-MIT.txt",
    "LICENSES/CompVis-taming-transformers-MIT.txt",
    "LICENSES/facebookresearch-DiT-CC-BY-NC-4.0.txt",
    "LICENSES/openai-baselines-MIT.txt",
    "LICENSES/openai-guided-diffusion-MIT.txt",
    "guided_diffusion/__init__.py", "guided_diffusion/condition_functions.py",
    "guided_diffusion/dist_util.py", "guided_diffusion/dit.py",
    "guided_diffusion/fp16_util.py", "guided_diffusion/gaussian_diffusion.py",
    "guided_diffusion/logger.py", "guided_diffusion/losses.py",
    "guided_diffusion/midi_util.py", "guided_diffusion/nn.py",
    "guided_diffusion/pr_datasets_all.py", "guided_diffusion/respace.py",
    "guided_diffusion/script_util.py", "guided_diffusion/unet.py",
    "music_rule_guidance/__init__.py", "music_rule_guidance/music_rules.py",
    "music_rule_guidance/piano_roll_to_chord.py", "music_rule_guidance/rule_maps.py",
    "taming-transformers/configs/pr/kl/f8-all-onset.yaml", "taming/__init__.py",
    "taming/lr_scheduler.py", "taming/models/__init__.py",
    "taming/models/klvae_pedal.py", "taming/modules/diffusionmodules/model.py",
    "taming/modules/distributions/distributions.py",
}
_PINNED_RELEASE_MEDIA = {
    "vendor/MIDIDDSP/midi_example/ode_to_joy.mid":
        "d462f85db338179b6a426dc3097bafabdde991c82553ded49a0a0ee344ea82e0",
    "vendor/ArriettyExamples/synthetic_phrase.mid":
        "e379bad8a39239d415b40553b7755766ad12df92389500956991dffbd6663df0",
    "vendor/ArriettyExamples/synthetic_phrase.wav":
        "d1875356d268088b584b98b1c34e7f9e6d7c1a74ca196c90e6f31b40676ef6de",
    "vendor/NSynth/example/bass_synthetic_033-022-050.wav":
        "63fed9066731b7044240c8ab98222b12dbadda0520556f5934422e9a51055f28",
}

_OWN_EXAMPLE_PINS = {'vendor/ArriettyExamples/LICENSE': '5de0507ee6978225796e25fdba944bed2d90682d45f394efb23cf4f12f1f468d', 'vendor/ArriettyExamples/synthetic_phrase.mid': 'e379bad8a39239d415b40553b7755766ad12df92389500956991dffbd6663df0', 'vendor/ArriettyExamples/synthetic_phrase.txt': '859654c479902fc9e7d793111797a5948492aed686fcedededc253c2aecb5f41', 'vendor/ArriettyExamples/synthetic_phrase.wav': 'd1875356d268088b584b98b1c34e7f9e6d7c1a74ca196c90e6f31b40676ef6de'}
_PINNED_RELEASE_MEDIA.update(_OWN_EXAMPLE_PINS)
_PINNED_VENDOR_CONFIGS = {
    "vendor/YuE/inference/xcodec_mini_infer/final_ckpt/config.yaml":
        "62b7347d06dc1513cb84dd9b4c77b64451243514efce5d0840dd80056a3cee05",
    "vendor/YuE/inference/xcodec_mini_infer/semantic_ckpts/hf_1_325000/config.json":
        "25ce1ac0acb31d3c461059ce2805ebb71764cedc56f7a0019d78649e382997f7",
    "vendor/YuE/inference/xcodec_mini_infer/semantic_ckpts/hf_1_325000/preprocessor_config.json":
        "5741b9983054da1d781b7db5040aae52e137dfa5e721995386e3e74082920e68",
}
_EXTERNAL_SONGBLOOM_POS = {
    "vendor/SongBloom/SongBloom/g2p/cn_zh_g2p/nltk_data/taggers/averaged_perceptron_tagger/averaged_perceptron_tagger.pickle",
    "vendor/SongBloom/SongBloom/g2p/cn_zh_g2p/nltk_data/taggers/averaged_perceptron_tagger.zip",
}

def _private_release_path(path: str | Path) -> bool:
    parts = str(path).replace("\\", "/").lower().split("/")
    return bool({".private", ".dev"}.intersection(parts)) or (
        parts[-1].startswith("state") and parts[-1].endswith(".md")
    )


def _check_release_tree(root: Path) -> None:
    for parent, directories, files in os.walk(root):
        for name in (*directories, *files):
            relative = (Path(parent) / name).relative_to(root)
            if _private_release_path(relative):
                raise RuntimeError(f"Private file in build directory: {relative}; use a fresh build directory.")


def _filter_sdist_sources(root: Path) -> None:
    for metadata in root.rglob("*.egg-info/SOURCES.txt"):
        original = metadata.read_bytes()
        public = b"".join(
            line for line in original.splitlines(keepends=True)
            if not _private_release_path(line.decode("utf-8").rstrip("\r\n"))
        )
        if public == original:
            continue
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(dir=metadata.parent, delete=False) as temporary:
                temporary_path = Path(temporary.name)
                temporary.write(public)
            os.chmod(temporary_path, stat.S_IMODE(metadata.stat().st_mode))
            os.replace(temporary_path, metadata)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)


def _release_vendor_path_allowed(item: Path) -> bool:
    if item.as_posix() in _EXTERNAL_SONGBLOOM_POS:
        return False
    if item.parts[:5] in {
        ("vendor", "YuE", "inference", "xcodec_mini_infer", "final_ckpt"),
        ("vendor", "YuE", "inference", "xcodec_mini_infer", "semantic_ckpts"),
    }:
        return item.as_posix() in _PINNED_VENDOR_CONFIGS
    return (not any(item.parts[:len(prefix)] == prefix for prefix in _VENDOR_EXCLUDED_PREFIXES)
            and (item.parts[:2] != ("vendor", "ArriettyExamples")
                 or item.as_posix() in _OWN_EXAMPLE_PINS))


class VerifiedBuildPy(build_py):
    def find_data_files(self, package, src_dir):
        return [
            name for name in super().find_data_files(package, src_dir)
            if not _private_release_path(os.path.relpath(name, src_dir))
        ]

    def run(self) -> None:
        root = Path(__file__).resolve().parent
        stale_pos = [
            Path(self.build_lib) / "arrietty/vendors/songbloom/g2p/cn_zh_g2p/nltk_data/taggers/averaged_perceptron_tagger/averaged_perceptron_tagger.pickle",
            *(Path(self.build_lib) / "arrietty/_vendor" / Path(name).relative_to("vendor")
              for name in _EXTERNAL_SONGBLOOM_POS),
        ]
        if any(path.exists() or path.is_symlink() for path in stale_pos):
            raise RuntimeError("The build directory contains stale SongBloom POS model data; use a fresh build directory.")
        index = root / "web" / "index.html"
        if not index.is_file():
            raise RuntimeError("web/index.html is missing; build the frontend before packaging.")
        references = re.findall(
            r'(?:src|href)="(?:\./|/)?([^":?#]+)"',
            index.read_text(encoding="utf-8"),
        )
        if not references:
            raise RuntimeError("web/index.html does not reference a production frontend bundle.")
        missing = [relative for relative in references if not (root / "web" / relative).is_file()]
        if missing:
            raise RuntimeError(
                "Frontend bundle is incomplete; run `npm ci && npm run build` at the repository root. "
                "Missing: " + ", ".join(missing)
            )
        super().run()
        _copy_vendor_tree(root, Path(self.build_lib) / "arrietty" / "_vendor")
        _check_release_tree(Path(self.build_lib))


def _vendor_files(root: Path) -> list[Path]:
    """Return release-owned vendor files without collecting local model assets."""
    if (root / ".git").exists():
        result = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", "vendor"], cwd=root,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
        )
        relative = [Path(item.decode("utf-8")) for item in result.stdout.split(b"\0") if item]
        # Git treats nested checkouts as opaque untracked repositories, so the
        # root inventory omits their contents. They are pinned release sources,
        # not runtime clones; enumerate them and apply the same deny-list below.
        vendor_root = root / "vendor"
        if vendor_root.is_dir():
            for checkout in vendor_root.iterdir():
                if checkout.is_dir() and (checkout / ".git").exists():
                    relative.extend(path.relative_to(root) for path in checkout.rglob("*") if path.is_file())
    else:
        relative = [path.relative_to(root) for path in (root / "vendor").rglob("*") if path.is_file()]
    # Release-owned examples may be ignored as audio by checkout-wide rules.
    relative.extend(Path(name) for name in _OWN_EXAMPLE_PINS if (root / name).is_file())
    production_source = (root / "setup.py").is_file() and (root / "src" / "arrietty").is_dir()
    for name in _PINNED_VENDOR_CONFIGS:
        if production_source and not (root / name).is_file():
            raise RuntimeError(f"Required pinned vendor config is missing: {name}")
        if (root / name).is_file():
            relative.append(Path(name))
    output = []
    for item in relative:
        source = root / item
        lowered = {part.lower() for part in item.parts}
        name = source.name.lower()
        media_pin = _PINNED_RELEASE_MEDIA.get(item.as_posix())
        if item.parts[:2] == ("vendor", "rule-guided-music"):
            runtime_relative = Path(*item.parts[2:]).as_posix()
            if runtime_relative not in _RULE_GUIDED_RUNTIME_FILES:
                continue
        if (
            not _release_vendor_path_allowed(item)
            or _has_symlink_ancestor(root, item) or not source.is_file()
            or lowered & _VENDOR_LOCAL_PARTS
            or _private_release_path(item)
            or (source.suffix.lower() in _VENDOR_BLOCKED_SUFFIXES and media_pin is None)
            or name in _VENDOR_BLOCKED_NAMES
            or (name.startswith(".env") and not name.endswith(".example"))
            or name.endswith(".log")
        ):
            continue
        if media_pin is not None and hashlib.sha256(source.read_bytes()).hexdigest() != media_pin:
            raise RuntimeError(f"Pinned release media changed: {item}")
        config_pin = _PINNED_VENDOR_CONFIGS.get(item.as_posix())
        if config_pin is not None and hashlib.sha256(source.read_bytes()).hexdigest() != config_pin:
            raise RuntimeError(f"Pinned vendor config changed: {item}")
        output.append(item)
    return sorted(set(output), key=lambda path: path.as_posix())


def _has_symlink_ancestor(root: Path, relative: Path) -> bool:
    current = root
    for part in relative.parts:
        current /= part
        if current.is_symlink():
            return True
    return False


def _copy_vendor_tree(root: Path, destination: Path) -> None:
    if destination.name != "_vendor" or destination.parent.name != "arrietty" or destination.is_symlink():
        raise RuntimeError(f"Refusing to reconcile unsafe vendor build destination: {destination}")
    files = _vendor_files(root)
    expected = {destination / relative.relative_to("vendor") for relative in files}
    if destination.is_dir():
        for existing in sorted(destination.rglob("*"), key=lambda path: len(path.parts), reverse=True):
            if existing.is_symlink():
                existing.unlink()
            elif existing.is_file() and existing not in expected:
                existing.unlink()
            elif existing.is_dir() and not any(existing.iterdir()):
                existing.rmdir()
    for relative in files:
        target = destination / relative.relative_to("vendor")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / relative, target)


def _normalize_tar_ownership(archive: Path) -> None:
    """Rewrite an sdist without build-machine user or group metadata."""
    compression = {
        ".gz": "w:gz", ".bz2": "w:bz2", ".xz": "w:xz",
    }.get(archive.suffix, "w")
    temporary = archive.with_name(f".{archive.name}.neutral")
    try:
        with tarfile.open(archive, "r:*") as source, tarfile.open(
            temporary, compression, format=tarfile.PAX_FORMAT,
        ) as target:
            for member in source:
                payload = source.extractfile(member) if member.isfile() else None
                member.uid = member.gid = 0
                member.uname = member.gname = ""
                member.pax_headers = {
                    key: value for key, value in member.pax_headers.items()
                    if key not in {"uid", "gid", "uname", "gname"}
                }
                target.addfile(member, payload)
        os.replace(temporary, archive)
    finally:
        temporary.unlink(missing_ok=True)


class NeutralSdist(sdist):
    def make_release_tree(self, base_dir, files) -> None:
        # setuptools obtains its file list from egg_info, bypassing the legacy
        # distutils get_file_list hook. Include vendor source at the actual
        # release-tree boundary so wheels rebuilt from the sdist retain it.
        root = Path(__file__).resolve().parent
        vendor_files = {relative.as_posix() for relative in _vendor_files(root)}
        selected = sorted({
            name for name in files
            if not name.replace("\\", "/").startswith("vendor/") and not _private_release_path(name)
        } | vendor_files)
        super().make_release_tree(base_dir, selected)
        _filter_sdist_sources(Path(base_dir))
        _check_release_tree(Path(base_dir))

    def make_archive(self, base_name, format, root_dir=None, base_dir=None,
                     owner=None, group=None):
        result = super().make_archive(base_name, format, root_dir, base_dir, owner, group)
        if format in {"tar", "gztar", "bztar", "xztar"}:
            _normalize_tar_ownership(Path(result))
        return result


setup(cmdclass={"build_py": VerifiedBuildPy, "sdist": NeutralSdist})
