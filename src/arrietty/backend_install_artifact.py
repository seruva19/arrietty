"""Resolve or deterministically reconstruct the exact installed Arrietty wheel."""
from __future__ import annotations

import base64
import csv
from email.parser import Parser
import hashlib
import io
import json
import os
import re
import sys
import sysconfig
import tempfile
import zipfile
from importlib import metadata
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname


class InstallArtifactError(RuntimeError):
    """The installed distribution cannot safely provide a reusable wheel."""


def default_artifact_cache() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "arrietty" / "install-artifacts"


def resolve_installed_wheel(
    distribution_name: str = "arrietty", *, cache_root: str | Path | None = None,
) -> Path:
    """Return a verified retained wheel or a verified deterministic rehydration.

    No index/network fallback is attempted. Editable and directory installs are
    deliberately rejected because their installed file inventory is not a release
    artifact boundary.
    """
    try:
        dist = metadata.distribution(distribution_name)
    except metadata.PackageNotFoundError as exc:
        raise InstallArtifactError(f"Distribution {distribution_name!r} is not installed") from exc
    name = dist.metadata.get("Name") or distribution_name
    version = dist.version
    direct = _direct_url(dist)
    retained = _retained_wheel(direct)
    if retained is not None:
        expected = _direct_archive_sha256(direct)
        if expected is not None:
            actual = _sha256_file(retained)
            if actual != expected:
                raise InstallArtifactError(f"Retained wheel sha256 mismatch: expected {expected}, got {actual}")
            _validate_wheel(retained, name, version)
            installed_payload, _ = _installed_payload(dist, name, version)
            _validate_cached_payload(retained, installed_payload)
            return retained
    if direct and (direct.get("dir_info") is not None or direct.get("vcs_info") is not None):
        editable = bool((direct.get("dir_info") or {}).get("editable"))
        kind = "editable" if editable else ("VCS source" if direct.get("vcs_info") is not None else "source directory")
        article = "an" if kind == "editable" else "a"
        raise InstallArtifactError(f"Cannot rehydrate a release wheel from {article} {kind} installation")
    return _rehydrate(dist, name, version, Path(cache_root) if cache_root else default_artifact_cache())


def acquire_backend_install_artifact(cache_root: Path | None = None) -> Path:
    """Acquire the exact installed Arrietty artifact for backend preparation."""
    return resolve_installed_wheel("arrietty", cache_root=cache_root)


def wheel_payload_sha256(path: str | Path) -> str:
    """Hash verified wheel members independently of ZIP container encoding."""
    source = Path(path)
    try:
        with zipfile.ZipFile(source) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)):
                raise InstallArtifactError("Wheel contains duplicate archive members")
            records = [name for name in names if name.endswith(".dist-info/RECORD")]
            if len(records) != 1:
                raise InstallArtifactError("Wheel must contain exactly one RECORD")
            _validate_archive_record(archive, records[0])
            digest = hashlib.sha256()
            for name in sorted(item for item in names if item != records[0]):
                member = PurePosixPath(name)
                if (member.is_absolute() or "\\" in name
                        or any(part in {"", ".", ".."} for part in member.parts)):
                    raise InstallArtifactError(f"Wheel contains an unsafe member path: {name}")
                encoded_name = name.encode("utf-8")
                data = archive.read(name)
                digest.update(len(encoded_name).to_bytes(8, "big"))
                digest.update(encoded_name)
                digest.update(len(data).to_bytes(8, "big"))
                digest.update(hashlib.sha256(data).digest())
            return digest.hexdigest()
    except (OSError, zipfile.BadZipFile, UnicodeError) as exc:
        raise InstallArtifactError(f"Wheel archive is invalid: {exc}") from exc


def _direct_url(dist: metadata.Distribution) -> dict:
    raw = dist.read_text("direct_url.json")
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except ValueError as exc:
        raise InstallArtifactError(f"Installed direct_url.json is invalid: {exc}") from exc
    if not isinstance(value, dict):
        raise InstallArtifactError("Installed direct_url.json must contain an object")
    return value


def _retained_wheel(direct: dict) -> Path | None:
    url = str(direct.get("url", ""))
    parsed = urlparse(url)
    if parsed.scheme != "file" or not unquote(parsed.path).lower().endswith(".whl"):
        return None
    if parsed.netloc not in ("", "localhost"):
        raise InstallArtifactError("Retained wheel file URL has a non-local authority")
    path = Path(url2pathname(unquote(parsed.path))).resolve()
    return path if path.is_file() else None


def _direct_archive_sha256(direct: dict) -> str | None:
    archive = direct.get("archive_info") or {}
    hashes = archive.get("hashes") or {}
    value = hashes.get("sha256")
    if value is None and str(archive.get("hash", "")).startswith("sha256="):
        value = str(archive["hash"]).split("=", 1)[1]
    value = str(value or "").lower()
    return value if re.fullmatch(r"[0-9a-f]{64}", value) else None


def _rehydrate(dist: metadata.Distribution, name: str, version: str, cache: Path) -> Path:
    files = list(dist.files or ())
    if not files:
        raise InstallArtifactError("Installed distribution exposes no RECORD file inventory")
    metadata_items = [item for item in files if str(item).replace("\\", "/").endswith(".dist-info/METADATA")]
    if len(metadata_items) != 1:
        raise InstallArtifactError("Installed distribution does not have exactly one recorded METADATA file")
    dist_info = Path(dist.locate_file(metadata_items[0])).resolve().parent
    if not dist_info.is_dir() or not dist_info.name.endswith(".dist-info"):
        raise InstallArtifactError("Installed distribution has no trustworthy dist-info directory")
    wheel_text = dist.read_text("WHEEL")
    if not wheel_text:
        raise InstallArtifactError("Installed distribution has no WHEEL metadata")
    tags = [line.split(":", 1)[1].strip() for line in wheel_text.splitlines() if line.startswith("Tag:")]
    if not tags or not all(re.fullmatch(r"[A-Za-z0-9_.]+-[A-Za-z0-9_.]+-[A-Za-z0-9_.]+", tag) for tag in tags):
        raise InstallArtifactError("Installed WHEEL metadata has no safe compatibility tag")
    stem = f"{_wheel_component(name)}-{_wheel_component(version)}"
    payload, installed_identity = _installed_payload(dist, name, version)
    if not payload or not any(path.endswith(".dist-info/METADATA") for path in payload):
        raise InstallArtifactError("Verified installed inventory does not contain wheel metadata")

    target = cache.expanduser().resolve() / installed_identity / f"{stem}-{tags[0]}.whl"
    if target.is_file():
        _validate_wheel(target, name, version)
        _validate_cached_payload(target, payload)
        return target

    record_name = next(path.rsplit("/", 1)[0] + "/RECORD" for path in payload if path.endswith(".dist-info/METADATA"))
    rows = [[path, f"sha256={_urlsafe_sha256(data)}", str(len(data))] for path, data in sorted(payload.items())]
    rows.append([record_name, "", ""])
    output = io.StringIO(newline="")
    csv.writer(output, lineterminator="\n").writerows(rows)
    payload[record_name] = output.getvalue().encode("utf-8")

    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    os.close(handle)
    temp_path = Path(temporary)
    try:
        with zipfile.ZipFile(temp_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            for path, data in sorted(payload.items()):
                info = zipfile.ZipInfo(path, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        _validate_wheel(temp_path, name, version)
        try:
            os.replace(temp_path, target)
        except OSError as exc:
            if not target.is_file():
                raise InstallArtifactError(f"Could not atomically publish reconstructed wheel: {exc}") from exc
        _validate_wheel(target, name, version)
        _validate_cached_payload(target, payload)
        return target
    finally:
        temp_path.unlink(missing_ok=True)


def _installed_payload(dist: metadata.Distribution, name: str, version: str) -> tuple[dict[str, bytes], str]:
    files = list(dist.files or ())
    hashed_sources = {
        PurePosixPath(str(item).replace("\\", "/"))
        for item in files
        if str(item).replace("\\", "/").endswith(".py")
        and getattr(item, "hash", None) is not None
        and getattr(item, "size", None) is not None
    }
    stem = f"{_wheel_component(name)}-{_wheel_component(version)}"
    entry_scripts = {ep.name.lower() for ep in dist.entry_points if ep.group in {"console_scripts", "gui_scripts"}}
    schemes = _scheme_roots()
    installer = (dist.read_text("INSTALLER") or "").strip()
    payload: dict[str, bytes] = {}
    identity_rows = ["arrietty-installed-wheel-rehydration-v2"]
    for item in files:
        record_name = PurePosixPath(str(item).replace("\\", "/"))
        if _generated_bytecode_record(record_name, item, hashed_sources):
            continue
        unresolved = Path(dist.locate_file(item))
        if unresolved.is_symlink() or _has_symlink_component(unresolved, schemes):
            raise InstallArtifactError(f"Recorded installed file is a symlink: {item}")
        located = unresolved.resolve()
        if not located.is_file():
            raise InstallArtifactError(f"Recorded installed file is missing, non-regular, or a symlink: {item}")
        data = _verify_record_entry(item, located)
        if _installer_generated_record(record_name, data, installer):
            identity_rows.append(
                f"{record_name.as_posix()}\0<verified-installer-metadata>\0"
                f"{getattr(item.hash, 'value', '')}\0{item.size}"
            )
            continue
        archive_name = _archive_name(located, schemes, stem, entry_scripts)
        if archive_name is None:
            identity_rows.append(f"{record_name.as_posix()}\0<verified-generated-entrypoint>")
            continue
        identity_rows.append(
            f"{record_name.as_posix()}\0{getattr(item.hash, 'mode', '')}\0"
            f"{getattr(item.hash, 'value', '')}\0{item.size}\0{archive_name}"
        )
        if archive_name in payload:
            raise InstallArtifactError(f"Two installed files map to the same wheel member: {archive_name}")
        payload[archive_name] = data
    installed_identity = hashlib.sha256("\n".join(sorted(identity_rows)).encode("utf-8")).hexdigest()
    return payload, installed_identity


def _generated_bytecode_record(
    path: PurePosixPath, item, hashed_sources: set[PurePosixPath],
) -> bool:
    if (path.suffix == ".pyc" and getattr(item, "hash", None) is None
            and getattr(item, "size", None) is None):
        match = re.fullmatch(
            rf"(?P<stem>.+)\.{re.escape(sys.implementation.cache_tag)}"
            r"(?:\.opt-[0-9]+)?\.pyc",
            path.name,
        )
        if match is not None:
            parent = path.parent.parent if path.parent.name == "__pycache__" else path.parent
            source_suffix = (*parent.parts, match.group("stem") + ".py")
            if any(
                len(source.parts) <= len(source_suffix)
                and tuple(source_suffix[-len(source.parts):]) == source.parts
                for source in hashed_sources
            ):
                return True
    if path.parent.name.endswith(".dist-info") and path.name == "RECORD":
        return True
    return False


def _installer_generated_record(path: PurePosixPath, data: bytes, installer: str) -> bool:
    if not path.parent.name.endswith(".dist-info"):
        return False
    if path.name in {"INSTALLER", "REQUESTED", "direct_url.json"}:
        return True
    if path.name != "uv_cache.json":
        return False
    if installer != "uv":
        raise InstallArtifactError("uv_cache.json is present without UV installer provenance")
    try:
        value = json.loads(data.decode("utf-8"))
    except (UnicodeError, ValueError) as exc:
        raise InstallArtifactError("Installed uv_cache.json is invalid") from exc
    if (not isinstance(value, dict)
            or set(value) != {"timestamp", "commit", "tags", "env", "directories"}
            or value["commit"] is not None or value["tags"] is not None
            or value["env"] != {} or value["directories"] != {}
            or not isinstance(value["timestamp"], dict)
            or set(value["timestamp"]) != {"secs_since_epoch", "nanos_since_epoch"}
            or not isinstance(value["timestamp"]["secs_since_epoch"], int)
            or isinstance(value["timestamp"]["secs_since_epoch"], bool)
            or value["timestamp"]["secs_since_epoch"] < 0
            or not isinstance(value["timestamp"]["nanos_since_epoch"], int)
            or isinstance(value["timestamp"]["nanos_since_epoch"], bool)
            or not 0 <= value["timestamp"]["nanos_since_epoch"] < 1_000_000_000):
        raise InstallArtifactError("Installed uv_cache.json has an unsupported schema")
    return True


def _scheme_roots() -> list[tuple[str, Path]]:
    paths = sysconfig.get_paths()
    ordered = []
    for scheme in ("purelib", "platlib", "headers", "scripts", "data"):
        value = paths.get(scheme)
        if value:
            pair = (scheme, Path(value).resolve())
            if pair not in ordered:
                ordered.append(pair)
    return ordered


def _archive_name(located: Path, schemes: list[tuple[str, Path]], stem: str, entry_scripts: set[str]) -> str | None:
    for scheme, root in schemes:
        try:
            relative = located.relative_to(root)
        except ValueError:
            continue
        posix = PurePosixPath(relative.as_posix())
        if any(part in {"", ".", ".."} for part in posix.parts):
            raise InstallArtifactError(f"Unsafe installed path: {located}")
        if scheme in {"purelib", "platlib"}:
            return posix.as_posix()
        if scheme == "scripts" and _script_entrypoint_name(posix.name) in entry_scripts:
            return None  # Generated by the installer from entry_points.txt.
        return f"{stem}.data/{scheme}/{posix.as_posix()}"
    raise InstallArtifactError(f"Recorded file is outside recognized installation schemes: {located}")


def _has_symlink_component(path: Path, schemes: list[tuple[str, Path]]) -> bool:
    lexical = Path(os.path.abspath(path))
    for _, root in schemes:
        try:
            relative = lexical.relative_to(root)
        except ValueError:
            continue
        current = root
        for part in relative.parts:
            current = current / part
            if current.is_symlink():
                return True
        return False
    return False


def _script_entrypoint_name(filename: str) -> str:
    lowered = filename.lower()
    for suffix in (".exe", "-script.py", ".py"):
        if lowered.endswith(suffix):
            lowered = lowered[: -len(suffix)]
    return lowered


def _verify_record_entry(item, located: Path) -> bytes:
    recorded_hash = getattr(item, "hash", None)
    recorded_size = getattr(item, "size", None)
    if recorded_hash is None or recorded_size is None:
        raise InstallArtifactError(f"Recorded file lacks hash or size: {item}")
    if recorded_hash.mode != "sha256":
        raise InstallArtifactError(f"Unsupported RECORD hash algorithm for {item}: {recorded_hash.mode}")
    data = located.read_bytes()
    if len(data) != int(recorded_size):
        raise InstallArtifactError(f"Installed file size mismatch for {item}")
    if _urlsafe_sha256(data) != recorded_hash.value.rstrip("="):
        raise InstallArtifactError(f"Installed file hash mismatch for {item}")
    return data


def _validate_wheel(path: Path, expected_name: str, expected_version: str) -> None:
    try:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)):
                raise InstallArtifactError("Wheel contains duplicate archive members")
            metadata_names = [name for name in names if name.endswith(".dist-info/METADATA")]
            record_names = [name for name in names if name.endswith(".dist-info/RECORD")]
            if len(metadata_names) != 1 or len(record_names) != 1:
                raise InstallArtifactError("Wheel must contain exactly one METADATA and RECORD")
            message = Parser().parsestr(archive.read(metadata_names[0]).decode("utf-8"))
            if _normalized_name(message.get("Name", "")) != _normalized_name(expected_name):
                raise InstallArtifactError("Wheel distribution name does not match the installed distribution")
            if message.get("Version") != expected_version:
                raise InstallArtifactError("Wheel version does not match the installed distribution")
            _validate_archive_record(archive, record_names[0])
    except (OSError, zipfile.BadZipFile, UnicodeError) as exc:
        raise InstallArtifactError(f"Wheel archive is invalid: {exc}") from exc


def _validate_cached_payload(path: Path, expected: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path) as archive:
        actual_names = {name for name in archive.namelist() if not name.endswith(".dist-info/RECORD")}
        expected_names = {name for name in expected if not name.endswith(".dist-info/RECORD")}
        if actual_names != expected_names:
            raise InstallArtifactError("Cached reconstructed wheel payload inventory does not match the installation")
        for name, data in expected.items():
            if name.endswith(".dist-info/RECORD"):
                continue
            if archive.read(name) != data:
                raise InstallArtifactError(f"Cached reconstructed wheel payload mismatch for {name}")


def _validate_archive_record(archive: zipfile.ZipFile, record_name: str) -> None:
    rows = list(csv.reader(io.StringIO(archive.read(record_name).decode("utf-8"))))
    table = {row[0]: row[1:] for row in rows if len(row) == 3}
    if set(table) != set(archive.namelist()):
        raise InstallArtifactError("Wheel RECORD inventory does not exactly match archive members")
    for name in archive.namelist():
        member = PurePosixPath(name)
        if (member.parent.name.endswith(".dist-info")
                and member.name in {"INSTALLER", "REQUESTED", "direct_url.json", "uv_cache.json"}):
            raise InstallArtifactError(
                f"Wheel archive contains installer-reserved metadata: {name}"
            )
        digest, size = table[name]
        if name == record_name:
            if digest or size:
                raise InstallArtifactError("Wheel RECORD must not hash itself")
            continue
        data = archive.read(name)
        if digest != f"sha256={_urlsafe_sha256(data)}" or size != str(len(data)):
            raise InstallArtifactError(f"Wheel RECORD mismatch for {name}")


def _wheel_component(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "_", value)


def _normalized_name(value: str) -> str:
    return re.sub(r"[-_.]+", "-", value).lower()


def _urlsafe_sha256(data: bytes) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
