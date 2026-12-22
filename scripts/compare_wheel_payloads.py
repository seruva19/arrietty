"""Compare the semantic payload of two Arrietty wheels."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import stat
import tarfile
import zipfile


REQUIRED_PREFIXES = (
    "arrietty/",
    "arrietty/vendors/",
    "share/arrietty/configs/",
    "share/arrietty/environments/",
    "share/arrietty/web/",
)
REQUIRED_FILES = ("share/arrietty/THIRD_PARTY_NOTICES.md",)
FORBIDDEN_PARTS = frozenset({".dev", ".git", ".private", "__pycache__", "node_modules"})


class PayloadMismatch(ValueError):
    """Raised when wheels do not contain the same publishable payload."""


def _validate_member_path(name: str, kind: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if path.is_absolute() or PureWindowsPath(name).drive or ".." in path.parts or "\\" in name:
        raise PayloadMismatch(f"unsafe {kind} member path: {name!r}")
    parts = {part.lower() for part in path.parts}
    filename = path.name.lower()
    if FORBIDDEN_PARTS.intersection(parts) or (filename.startswith("state") and filename.endswith(".md")):
        raise PayloadMismatch(f"forbidden {kind} member path: {name!r}")
    return path


def _normalized_name(name: str) -> str | None:
    path = _validate_member_path(name, "wheel")
    parts = list(path.parts)
    for index, part in enumerate(parts):
        if part.endswith(".dist-info"):
            if parts[index + 1 :] == ["RECORD"]:
                return None
            parts[index] = "{distribution}.dist-info"
            break
    return "/".join(parts)


def wheel_payload(path: Path) -> dict[str, str]:
    """Return normalized member names mapped to SHA-256 digests."""
    result: dict[str, str] = {}
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise PayloadMismatch(f"duplicate wheel member in {path}")
        _validate_record(path, archive)
        for info in archive.infolist():
            name = _normalized_name(info.filename)
            if info.is_dir():
                continue
            if stat.S_ISLNK(info.external_attr >> 16):
                raise PayloadMismatch(f"symlink wheel member in {path}: {info.filename}")
            if name is None:
                continue
            if name in result:
                raise PayloadMismatch(f"duplicate normalized wheel member in {path}: {name}")
            result[name] = hashlib.sha256(archive.read(info)).hexdigest()
    _require_arrietty_payload(path, result)
    return result


def validate_sdist(path: Path) -> int:
    """Reject private and unsafe source archive members, returning the member count."""
    with tarfile.open(path, "r:*") as archive:
        members = archive.getmembers()
        for member in members:
            _validate_member_path(member.name, "sdist")
    return len(members)


def _validate_record(path: Path, archive: zipfile.ZipFile) -> None:
    records = [name for name in archive.namelist() if name.endswith(".dist-info/RECORD")]
    if len(records) != 1:
        raise PayloadMismatch(f"wheel must contain exactly one RECORD: {path}")
    rows = list(csv.reader(io.StringIO(archive.read(records[0]).decode("utf-8"))))
    indexed: dict[str, tuple[str, str]] = {}
    for row in rows:
        if len(row) != 3 or row[0] in indexed:
            raise PayloadMismatch(f"invalid or duplicate RECORD row in {path}")
        indexed[row[0]] = (row[1], row[2])
    if set(indexed) != set(archive.namelist()):
        raise PayloadMismatch(f"RECORD inventory differs from wheel members: {path}")
    for name in archive.namelist():
        digest, size = indexed[name]
        if name == records[0]:
            if digest or size:
                raise PayloadMismatch(f"RECORD self-row must be unhashed: {path}")
            continue
        if not digest.startswith("sha256=") or not size.isdecimal():
            raise PayloadMismatch(f"wheel member is not SHA-256 bound in RECORD: {name}")
        data = archive.read(name)
        expected = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
        if digest[7:] != expected or int(size) != len(data):
            raise PayloadMismatch(f"RECORD mismatch for wheel member: {name}")


def _require_arrietty_payload(path: Path, payload: dict[str, str]) -> None:
    installed_names = {_installed_name(name) for name in payload}
    missing = [prefix for prefix in REQUIRED_PREFIXES if not any(
        name.startswith(prefix) for name in installed_names
    )]
    missing.extend(name for name in REQUIRED_FILES if name not in installed_names)
    metadata = [name for name in payload if name.endswith(".dist-info/METADATA")]
    wheel = [name for name in payload if name.endswith(".dist-info/WHEEL")]
    entry_points = [name for name in payload if name.endswith(".dist-info/entry_points.txt")]
    if len(metadata) != 1:
        missing.append("one dist-info/METADATA")
    if len(wheel) != 1:
        missing.append("one dist-info/WHEEL")
    if len(entry_points) != 1:
        missing.append("one dist-info/entry_points.txt")
    if missing:
        raise PayloadMismatch(f"wheel lacks required Arrietty payload ({path}): {', '.join(missing)}")


def _installed_name(name: str) -> str:
    """Map wheel data members to their paths below the installation prefix.

    Wheel installers place ``{distribution}.data/data/...`` below ``sys.prefix``.
    This mapping is used only to locate required installed resources; semantic
    comparison and payload identities continue to use the exact wheel members.
    """
    parts = PurePosixPath(name).parts
    if len(parts) >= 3 and parts[0].endswith(".data") and parts[1] == "data":
        return "/".join(parts[2:])
    return name


def payload_identity(payload: dict[str, str]) -> str:
    encoded = b"".join(
        name.encode("utf-8") + b"\0" + bytes.fromhex(payload[name])
        for name in sorted(payload)
    )
    return hashlib.sha256(encoded).hexdigest()


def wheel_payload_identity(path: Path) -> str:
    """Match Arrietty's installed-artifact payload identity algorithm."""
    digest = hashlib.sha256()
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        records = [name for name in names if name.endswith(".dist-info/RECORD")]
        if len(records) != 1:
            raise PayloadMismatch(f"wheel must contain exactly one RECORD: {path}")
        for name in sorted(item for item in names if item != records[0]):
            encoded_name = name.encode("utf-8")
            data = archive.read(name)
            digest.update(len(encoded_name).to_bytes(8, "big"))
            digest.update(encoded_name)
            digest.update(len(data).to_bytes(8, "big"))
            digest.update(hashlib.sha256(data).digest())
    return digest.hexdigest()


def compare_wheels(direct: Path, rebuilt: Path, *, sdist: Path | None = None) -> dict[str, object]:
    sdist_member_count = validate_sdist(sdist) if sdist is not None else None
    direct_payload = wheel_payload(direct)
    rebuilt_payload = wheel_payload(rebuilt)
    missing = sorted(direct_payload.keys() - rebuilt_payload.keys())
    unexpected = sorted(rebuilt_payload.keys() - direct_payload.keys())
    changed = sorted(
        name for name in direct_payload.keys() & rebuilt_payload.keys()
        if direct_payload[name] != rebuilt_payload[name]
    )
    if missing or unexpected or changed:
        raise PayloadMismatch(json.dumps({
            "missing_from_rebuilt": missing,
            "unexpected_in_rebuilt": unexpected,
            "changed": changed,
        }, sort_keys=True))
    direct_identity = payload_identity(direct_payload)
    rebuilt_identity = payload_identity(rebuilt_payload)
    if direct_identity != rebuilt_identity:
        raise PayloadMismatch("wheel payload identities differ")
    direct_wheel_identity = wheel_payload_identity(direct)
    rebuilt_wheel_identity = wheel_payload_identity(rebuilt)
    if direct_wheel_identity != rebuilt_wheel_identity:
        raise PayloadMismatch("Arrietty wheel payload identities differ")
    result = {
        "status": "pass",
        "direct_wheel": str(direct),
        "rebuilt_wheel": str(rebuilt),
        "member_count": len(direct_payload),
        "normalized_payload_sha256": direct_identity,
        "wheel_payload_sha256": direct_wheel_identity,
        "required_prefixes": list(REQUIRED_PREFIXES),
        "required_files": list(REQUIRED_FILES),
        "record_ignored": True,
    }
    if sdist is not None:
        result["sdist"] = str(sdist)
        result["sdist_member_count"] = sdist_member_count
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--direct", type=Path, required=True)
    parser.add_argument("--rebuilt", type=Path, required=True)
    parser.add_argument("--sdist", type=Path)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    result = compare_wheels(args.direct, args.rebuilt, sdist=args.sdist)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
