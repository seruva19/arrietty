#!/usr/bin/env python3
"""Create a clean, deterministic source release without Git or local runtime state."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
import zipfile
from typing import NamedTuple

PUBLIC_DIRS = frozenset({
    ".github", "src", "frontend", "web", "vendor", "configs", "docs", "scripts",
    "tests", "environments", "LICENSES",
})
PUBLIC_NOTEBOOK_FILES = frozenset({"notebooks/arrietty_demo.ipynb"})
PUBLIC_ROOT_FILES = frozenset({
    "AGENTS.md", "CHANGELOG.md", "NOTICE", "Dockerfile", ".dockerignore", "CITATION.cff",
    "CODE_OF_CONDUCT.md", ".gitattributes", ".gitignore", "LICENSE", "MANIFEST.in",
    "package-lock.json", "package.json", "pyproject.toml", "README.md", "requirements.txt",
    "setup.py", "THIRD_PARTY_NOTICES.md", "uv.lock",
})
PUBLIC_DATASET_FILES = frozenset({
    "datasets/example-manifest.csv", "datasets/funmusic-manifest.csv",
    "datasets/audiox-example-manifest.csv", "datasets/audiox-example.wav", "datasets/LICENSE",
    "datasets/folkrnn/cc0-example-v1.txt",
})
PRIVATE_SCRIPT_FILES = frozenset({
    "scripts/acceptance_all_backends.py",
    "scripts/audit_backend_surfaces.py",
    "scripts/audit_runtime_imports.py",
    "scripts/check_release_licenses.py",
    "scripts/check_release_vendor.py",
    "scripts/music3_make_acceptance_fixture.py",
    "scripts/release_audition.py",
    "scripts/heartlib_bridge_eval.py",
    "scripts/heartlib_bridge_multi.py",
    "scripts/heartlib_bridge_probe.py",
    "scripts/heartlib_bridge_train.py",
    "scripts/heartlib_lm_train.py",
    "scripts/heartlib_muq_test.py",
    "scripts/heartlib_recon_metric.py",
    "scripts/heartlib_tokens_dump.py",
})
REQUIRED_RELEASE_FILES = frozenset({
    "NOTICE", "Dockerfile", ".dockerignore", *PUBLIC_NOTEBOOK_FILES,
    "datasets/audiox-example-manifest.csv",
    "datasets/audiox-example.wav",
    "datasets/LICENSE",
    "datasets/folkrnn/cc0-example-v1.txt",
    "vendor/ArriettyExamples/synthetic_phrase.wav",
    "vendor/ArriettyExamples/synthetic_phrase.mid",
    "vendor/ArriettyExamples/synthetic_phrase.txt",
    "vendor/ArriettyExamples/LICENSE",
    "vendor/RVC/MIT协议暨相关引用库协议",
    "vendor/YuE/inference/xcodec_mini_infer/final_ckpt/config.yaml",
    "vendor/YuE/inference/xcodec_mini_infer/semantic_ckpts/hf_1_325000/config.json",
    "vendor/YuE/inference/xcodec_mini_infer/semantic_ckpts/hf_1_325000/preprocessor_config.json",
})
BLOCKED_NAMES = frozenset({
    ".env", "credentials", "credentials.json", "id_dsa", "id_ecdsa", "id_ed25519",
    "id_rsa", "known_hosts", "cookies", "cookies.sqlite", "login data",
})
BLOCKED_SUFFIXES = frozenset({".ckpt", ".gguf", ".onnx", ".pt", ".pth", ".safetensors"})
LOCAL_PARTS = frozenset({
    ".agents", ".claude", ".codex", ".dev", ".dev-history", ".git", ".mypy_cache",
    ".pytest_cache", ".ruff_cache", ".venv", ".git_disabled", "__pycache__", "node_modules", "venv",
})
PRIVATE_RELEASE_PREFIXES = (
    PurePosixPath("docs/internal"),
    PurePosixPath("vendor/MLPSinger/example"),
    PurePosixPath("vendor/Shao"),
    PurePosixPath("vendor/HQSVC"),
    PurePosixPath("vendor/SongEcho"),
    PurePosixPath("vendor/YingMusicSingerV1"),
    PurePosixPath("vendor/Tango"),
)
EXTERNAL_SONGBLOOM_POS = frozenset({
    "src/arrietty/vendors/songbloom/g2p/cn_zh_g2p/nltk_data/taggers/averaged_perceptron_tagger/averaged_perceptron_tagger.pickle",
    "vendor/SongBloom/SongBloom/g2p/cn_zh_g2p/nltk_data/taggers/averaged_perceptron_tagger/averaged_perceptron_tagger.pickle",
    "vendor/SongBloom/SongBloom/g2p/cn_zh_g2p/nltk_data/taggers/averaged_perceptron_tagger.zip",
})
SECRET_TEXT = re.compile(
    rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"
    rb"|\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"
    rb"|\b(?:gh[opusr]_[A-Za-z0-9]{30,}|hf_[A-Za-z0-9]{30,})\b"
    rb"|\bsk-[A-Za-z0-9_-]{20,}\b"
    rb"|^\s*(?:password|passwd|secret|access[_-]?token|api[_-]?key)\s*[:=]\s*"
    rb"(?P<quote>['\"])(?P<value>[^'\"\r\n]{16,})(?P=quote)\s*[,;]?\s*$",
    re.IGNORECASE | re.MULTILINE,
)
PRIVATE_DOC_LINK = re.compile(
    rb"!?\[(?P<label>[^\]]*)\]\((?P<target>[^)\r\n]*)\)",
    re.IGNORECASE,
)
PRIVATE_DOC_REFERENCE = re.compile(
    rb"(?<![A-Za-z0-9:/])(?:docs/|(?:\.\./)+|\./)?internal/[^\s)`\]'\",,;]+",
    re.IGNORECASE,
)
PRIVATE_DOC_TARGET = re.compile(rb"^(?:docs/|(?:\.\./)+|\./)?internal/", re.IGNORECASE)
INTERNAL_EVIDENCE_NOTICE = b"internal evidence not included in this distribution"
PUBLIC_DOC_SOURCE_FILES = frozenset({
    "scripts/backend_doc_templates.py",
    "scripts/generate_backend_docs.py",
    "scripts/generate_node_docs.py",
    "scripts/node_doc_templates.py",
    "src/arrietty/backend_readiness.py",
    "src/arrietty/model_backends/magenta_rnn.py",
    "src/arrietty/model_backends/musicvae.py",
    "src/arrietty/model_backends/notochord.py",
    "src/arrietty/model_backends/tria.py",
})
EPOCH = (1980, 1, 1, 0, 0, 0)
VENDOR_BINARY_SUFFIXES = frozenset({".bin", ".mp3", ".pb", ".wav"})

OWN_EXAMPLE_PINS = {'vendor/ArriettyExamples/LICENSE': '5de0507ee6978225796e25fdba944bed2d90682d45f394efb23cf4f12f1f468d', 'vendor/ArriettyExamples/synthetic_phrase.mid': 'e379bad8a39239d415b40553b7755766ad12df92389500956991dffbd6663df0', 'vendor/ArriettyExamples/synthetic_phrase.txt': '859654c479902fc9e7d793111797a5948492aed686fcedededc253c2aecb5f41', 'vendor/ArriettyExamples/synthetic_phrase.wav': 'd1875356d268088b584b98b1c34e7f9e6d7c1a74ca196c90e6f31b40676ef6de'}
OWN_DATASET_PINS = {
    "datasets/audiox-example-manifest.csv": "77208d278f811e7c386268a59f179f9445cae54aa3acecd1b3a066cb3c49dac1",
    "datasets/audiox-example.wav": "aff2fd0db4c3fdf1b08b1cae86762e15c324af8c23ff3d6f99594259c6992993",
    "datasets/LICENSE": "79d972abe95849304f348f1ac0d5c7a4f6bfaea1575782bacb097ba550b5875e",
}
YUE_METADATA_PINS = {
    "vendor/YuE/inference/xcodec_mini_infer/final_ckpt/config.yaml": "62b7347d06dc1513cb84dd9b4c77b64451243514efce5d0840dd80056a3cee05",
    "vendor/YuE/inference/xcodec_mini_infer/semantic_ckpts/hf_1_325000/config.json": "25ce1ac0acb31d3c461059ce2805ebb71764cedc56f7a0019d78649e382997f7",
    "vendor/YuE/inference/xcodec_mini_infer/semantic_ckpts/hf_1_325000/preprocessor_config.json": "5741b9983054da1d781b7db5040aae52e137dfa5e721995386e3e74082920e68",
}

class ExportError(RuntimeError):
    pass


class Snapshot(NamedTuple):
    name: str
    data: bytes
    executable: bool


def _git_candidates(source: Path) -> list[str]:
    command = ["git", "-C", str(source), "ls-files", "--cached", "--others", "--exclude-standard", "-z"]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if result.returncode:
        raise ExportError("Could not enumerate tracked and nonignored source files with Git")
    names = [item.decode("utf-8") for item in result.stdout.split(b"\0") if item]
    # Root Git treats nested vendor checkouts as opaque repositories. The wheel
    # builder inventories them separately; the clean-source exporter must do
    # the same or its staged wheel loses runtime source and license texts.
    vendor_root = source / "vendor"
    if vendor_root.is_dir():
        for checkout in vendor_root.iterdir():
            if not checkout.is_dir() or not (checkout / ".git").exists():
                continue
            for path in checkout.rglob("*"):
                if not path.is_file() or path.is_symlink():
                    continue
                relative = PurePosixPath(path.relative_to(source).as_posix())
                lower_name = path.name.lower()
                if (
                    _local_runtime_path(relative)
                    or path.suffix.lower() in VENDOR_BINARY_SUFFIXES
                    or lower_name in BLOCKED_NAMES
                    or (lower_name.startswith(".env") and not lower_name.endswith(".example"))
                    or lower_name.endswith(".log")
                ):
                    continue
                names.append(relative.as_posix())
    # These are small, release-owned inputs rather than runtime datasets or
    # model assets. Keep them even if a source checkout's ignore/tracking state
    # would otherwise hide them from Git's candidate list.
    if (source / "scripts" / "export_release.py").is_file() and (source / "src" / "arrietty").is_dir():
        for relative in sorted(REQUIRED_RELEASE_FILES):
            if not source.joinpath(*PurePosixPath(relative).parts).is_file():
                raise ExportError(f"Required release file is missing: {relative}")
            names.append(relative)
    return names


def _allowed(relative: str) -> bool:
    path = PurePosixPath(relative.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or not path.parts:
        return False
    if path.as_posix() in EXTERNAL_SONGBLOOM_POS:
        return False
    if path.parts[0] == "notebooks":
        return path.as_posix() in PUBLIC_NOTEBOOK_FILES
    if len(path.parts) == 1:
        return path.name in PUBLIC_ROOT_FILES
    if path.parts[:2] == ("vendor", "ArriettyExamples"):
        return path.as_posix() in OWN_EXAMPLE_PINS
    if path.parts[:5] == ("vendor", "YuE", "inference", "xcodec_mini_infer", "final_ckpt") or path.parts[:5] == (
        "vendor", "YuE", "inference", "xcodec_mini_infer", "semantic_ckpts"
    ):
        return path.as_posix() in YUE_METADATA_PINS
    if path.parts[0] == "datasets":
        return path.as_posix() in PUBLIC_DATASET_FILES
    if path.parts[0] == "scripts" and path.as_posix() in PRIVATE_SCRIPT_FILES:
        return False
    if path.parts[0] == "docs":
        return (
            len(path.parts) >= 3
            and (
                path.parts[1] == "assets"
                or (path.parts[1] == "common" and path.suffix == ".md")
                or path.as_posix() == "docs/backends/README.md"
                or (path.parts[1] == "backends" and len(path.parts) == 4 and path.name == "README.md")
                or (path.parts[1] == "backends" and len(path.parts) == 4
                    and path.name == "nodes.md")
            )
        )
    return path.parts[0] in PUBLIC_DIRS


def _local_runtime_path(path: PurePosixPath) -> bool:
    lowered = [part.lower() for part in path.parts]
    if any(part in LOCAL_PARTS or part.startswith(".tmp") for part in lowered):
        return True
    return lowered[0] == "frontend" and any(
        part in {"browser-profile", "browser-profiles"} or part.endswith("-profile")
        for part in lowered[1:]
    )


def _private_release_path(path: PurePosixPath) -> bool:
    """Return paths retained for development/audit but not public distribution."""
    return any(path == prefix or prefix in path.parents for prefix in PRIVATE_RELEASE_PREFIXES)


def _has_symlink_ancestor(source: Path, relative: PurePosixPath) -> bool:
    current = source
    for part in relative.parts:
        current /= part
        if current.is_symlink():
            return True
    return False


def _validate_content(relative: str, path: Path, data: bytes) -> None:
    if relative in OWN_EXAMPLE_PINS and hashlib.sha256(data).hexdigest() != OWN_EXAMPLE_PINS[relative]:
        raise ExportError(f"Pinned release media changed: {relative}")
    if relative in OWN_DATASET_PINS and hashlib.sha256(data).hexdigest() != OWN_DATASET_PINS[relative]:
        raise ExportError(f"Pinned release dataset fixture changed: {relative}")
    if relative in YUE_METADATA_PINS and hashlib.sha256(data).hexdigest() != YUE_METADATA_PINS[relative]:
        raise ExportError(f"Pinned YuE xcodec metadata changed: {relative}")
    lower_name = path.name.lower()
    if lower_name in BLOCKED_NAMES or (lower_name.startswith(".env") and not lower_name.endswith(".example")):
        raise ExportError(f"Credential-like file is not permitted in a release: {relative}")
    if b"\0" in data[:8192]:
        return
    for match in SECRET_TEXT.finditer(data):
        value = (match.groupdict().get("value") or b"").lower()
        placeholders = (b"example", b"dummy", b"placeholder", b"changeme", b"your_", b"test_")
        if value and any(marker in value for marker in placeholders):
            continue
        raise ExportError(f"Potential credential text found in release input: {relative}")


def collect_release_files(source: Path, candidates: list[str] | None = None) -> list[tuple[str, Path]]:
    source = source.resolve(strict=True)
    selected: list[tuple[str, Path]] = []
    seen: set[str] = set()
    for raw in _git_candidates(source) if candidates is None else candidates:
        relative = PurePosixPath(str(raw).replace("\\", "/")).as_posix()
        parsed = PurePosixPath(relative)
        if parsed.is_absolute() or ".." in parsed.parts:
            raise ExportError(f"Release input contains path traversal: {relative}")
        if not _allowed(relative):
            continue
        if relative in seen:
            continue
        seen.add(relative)
        if _local_runtime_path(parsed) or _private_release_path(parsed):
            continue
        path = source.joinpath(*parsed.parts)
        if _has_symlink_ancestor(source, parsed):
            raise ExportError(f"Release input must not be a symlink: {relative}")
        try:
            resolved = path.resolve(strict=True)
            resolved.relative_to(source)
        except (FileNotFoundError, ValueError) as exc:
            raise ExportError(f"Release input escapes the source tree or is missing: {relative}") from exc
        if not resolved.is_file():
            continue
        lower_name = resolved.name.lower()
        if lower_name.endswith(".log") or resolved.suffix.lower() in BLOCKED_SUFFIXES:
            continue
        data = resolved.read_bytes()
        _validate_content(relative, resolved, data)
        selected.append((relative, resolved))
    selected.sort(key=lambda item: item[0])
    if not selected:
        raise ExportError("No release files matched the public source allowlist")
    return selected


def _snapshot(source: Path, files: list[tuple[str, Path]]) -> list[Snapshot]:
    result = []
    for name, path in files:
        relative = PurePosixPath(name)
        try:
            if _has_symlink_ancestor(source, relative):
                raise ValueError
            path.resolve(strict=True).relative_to(source)
        except (FileNotFoundError, ValueError) as exc:
            raise ExportError(f"Release input changed or escaped during snapshot: {name}") from exc
        data = path.read_bytes()
        _validate_content(name, path, data)
        result.append(Snapshot(name, data, bool(path.stat().st_mode & 0o111)))
    return result


def _manifest(files: list[Snapshot], rewrites: dict[str, int] | None = None) -> bytes:
    entries = [{"path": item.name, "sha256": hashlib.sha256(item.data).hexdigest(),
                "size": len(item.data)} for item in files]
    document = {"format_version": 1, "files": entries}
    if rewrites:
        document["release_rewrites"] = {
            "policy": "excluded-internal-evidence-references",
            "notice": INTERNAL_EVIDENCE_NOTICE.decode("ascii"),
            "files": [{"path": path, "references": count} for path, count in sorted(rewrites.items())],
        }
    return (json.dumps(document, indent=2, sort_keys=True) + "\n").encode()


def _rewrite_private_document_links(files: list[Snapshot]) -> tuple[list[Snapshot], dict[str, int]]:
    rewritten: list[Snapshot] = []
    report: dict[str, int] = {}
    for item in files:
        if not item.name.lower().endswith(".md") and item.name not in PUBLIC_DOC_SOURCE_FILES:
            rewritten.append(item)
            continue
        count = 0

        def replace_link(match: re.Match[bytes]) -> bytes:
            nonlocal count
            target = match.group("target").strip().strip(b"<>")
            if not PRIVATE_DOC_TARGET.match(target):
                return match.group(0)
            count += 1
            label = match.group("label").strip() or b"Evidence"
            return label + b" (" + INTERNAL_EVIDENCE_NOTICE + b")"

        data = PRIVATE_DOC_LINK.sub(replace_link, item.data)

        def replace_reference(_: re.Match[bytes]) -> bytes:
            nonlocal count
            count += 1
            return b"[" + INTERNAL_EVIDENCE_NOTICE + b"]"

        data = PRIVATE_DOC_REFERENCE.sub(replace_reference, data)
        if count:
            report[item.name] = count
            if PRIVATE_DOC_REFERENCE.search(data):
                raise ExportError(f"Internal documentation path survived release rewrite: {item.name}")
        rewritten.append(Snapshot(item.name, data, item.executable))
    return rewritten, report


def _write_zip(output: Path, files: list[Snapshot], manifest: bytes) -> None:
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for item in files + [Snapshot("RELEASE-MANIFEST.json", manifest, False)]:
            name, data, executable = item
            info = zipfile.ZipInfo(name, EPOCH)
            info.external_attr = (0o755 if executable else 0o644) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)


def _write_tar(output: Path, files: list[Snapshot], manifest: bytes) -> None:
    with output.open("xb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w", format=tarfile.PAX_FORMAT) as archive:
            for item in files + [Snapshot("RELEASE-MANIFEST.json", manifest, False)]:
                name, data, executable = item
                info = tarfile.TarInfo(name)
                info.mode, info.size, info.mtime = (0o755 if executable else 0o644), len(data), 0
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                archive.addfile(info, io.BytesIO(data))


def export_release(source: Path, output: Path, *, candidates: list[str] | None = None) -> dict[str, object]:
    source = source.resolve(strict=True)
    output_lexical = output.expanduser().absolute()
    output = output_lexical.resolve()
    try:
        output_lexical.relative_to(source)
    except ValueError:
        if output == source or source in output.parents:
            raise ExportError("Release output resolves inside the source checkout")
    else:
        release_roots = [(source / "output" / "releases").absolute()]
        release_root = next((root for root in release_roots if root in output_lexical.parents), None)
        if release_root is None:
            raise ExportError("In-checkout release output must be under output/releases")
        if release_root.resolve() != release_root:
            raise ExportError("Release output directory must not traverse a symlink")
        try:
            output.relative_to(release_root.resolve())
        except ValueError as exc:
            raise ExportError("Release output resolves outside its release directory") from exc
        current = source
        for part in output_lexical.relative_to(source).parts[:-1]:
            current /= part
            if current.is_symlink():
                raise ExportError("Release output must not traverse a symlink")
    if output.exists():
        raise ExportError(f"Release output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    paths = collect_release_files(source, candidates)
    files = _snapshot(source, paths)
    files, rewrites = _rewrite_private_document_links(files)
    manifest = _manifest(files, rewrites)
    if output.name.endswith(".tar.gz") or output.suffix == ".tgz":
        _write_tar(output, files, manifest)
    elif output.suffix == ".zip":
        _write_zip(output, files, manifest)
    else:
        raise ExportError("Release output must end in .zip, .tar.gz, or .tgz")
    return {"output": str(output), "files": len(files), "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New archive outside the checkout or under output/releases")
    parser.add_argument("--source", type=Path, default=Path.cwd())
    args = parser.parse_args()
    try:
        result = export_release(args.source, args.output)
    except ExportError as exc:
        parser.error(str(exc))
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
