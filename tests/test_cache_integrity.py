from copy import deepcopy
import hashlib
from pathlib import Path
import subprocess
import sys

import pytest

from arrietty.cache_integrity import (
    MANIFEST_VERSION,
    canonical_bytes,
    compare_identities,
    file_fingerprint,
    identity_digest,
    make_identity,
    make_manifest,
    parse_manifest,
    validate_manifest,
    validate_schema,
)


def _identity(caller=None, model=None, policy=None, metadata=None):
    return make_identity(
        namespace="test", caller={"audio": "one"} if caller is None else caller,
        model={"backend": "backend", "variant": "one"} if model is None else model,
        policy={"sample_rate": 24000} if policy is None else policy,
        metadata=metadata, input_sha256=None,
    )


def test_canonical_identity_and_component_invalidation():
    first = _identity(caller={"b": [2, 1], "a": {"x": 1}})
    reordered = _identity(caller={"a": {"x": 1}, "b": [2, 1]})
    assert canonical_bytes(first) == canonical_bytes(reordered)
    assert identity_digest(first) == identity_digest(reordered)
    assert compare_identities(first, reordered).compatible
    changes = (
        (_identity(caller={"a": {"x": 2}, "b": [2, 1]}), "caller differs"),
        (_identity(caller=first["caller"], model={"backend": "backend", "variant": "two"}), "model differs"),
        (_identity(caller=first["caller"], policy={"sample_rate": 32000}), "policy differs"),
        (_identity(caller=first["caller"], metadata={"checkpoint": {"revision": "two"}}), "metadata differs"),
    )
    for changed, issue in changes:
        report = compare_identities(first, changed)
        assert report.status == "incompatible"
        assert issue in report.issues
        assert identity_digest(first) != identity_digest(changed)
    assert canonical_bytes({"value": True}) != canonical_bytes({"value": 1})
    with pytest.raises(ValueError):
        canonical_bytes({"value": float("nan")})
    with pytest.raises(TypeError):
        canonical_bytes({1: "ambiguous"})


def test_file_fingerprint_measures_actual_single_file_bytes(tmp_path):
    path = tmp_path / "checkpoint.bin"
    path.write_bytes(b"first")
    first = file_fingerprint(path)
    assert first["kind"] == "file_sha256_snapshot"
    assert first["path"] == str(path.resolve())
    assert first["bytes"] == 5
    assert first["sha256"] == hashlib.sha256(b"first").hexdigest()
    path.write_bytes(b"second")
    assert file_fingerprint(path)["sha256"] != first["sha256"]


def test_manifest_versions_identity_payload_and_schema_are_bound():
    identity = _identity(metadata={"model": {"revision": "one"}})
    schema = {
        "type": "dict", "items": {
            "latent": {"type": "tensor", "shape": [2, 3], "dtype": "torch.float32", "layout": "torch.strided"},
        },
    }
    manifest = make_manifest(identity, "a" * 32, "b" * 64, 12, schema)
    assert validate_manifest(manifest, identity, "a" * 32).valid
    for version in (0, MANIFEST_VERSION + 1, True, None):
        changed = deepcopy(manifest)
        changed["version"] = version
        assert not validate_manifest(changed, identity, "a" * 32).valid
    changed = deepcopy(manifest)
    changed["identity"]["caller"]["audio"] = "changed"
    assert not validate_manifest(changed, identity, "a" * 32).valid
    changed = deepcopy(manifest)
    changed["payload"]["file"] = "../outside.pt"
    assert not validate_manifest(changed, identity, "a" * 32).valid
    changed = deepcopy(manifest)
    changed["schema"]["items"]["latent"]["shape"] = [True, 3]
    assert not validate_manifest(changed, identity, "a" * 32).valid
    assert not validate_manifest(manifest, _identity(policy={"sample_rate": 32000}), "a" * 32).valid
    assert not validate_schema({"type": "tensor", "shape": [-1], "dtype": "x", "layout": "y"}).valid
    with pytest.raises(ValueError):
        parse_manifest(b'{"version":1,"version":1}')
    with pytest.raises(ValueError):
        parse_manifest(b'{"value":NaN}')


def test_core_does_not_eagerly_import_torch():
    src = Path(__file__).resolve().parents[1] / "src"
    script = (
        f"import sys; sys.path.insert(0, {str(src)!r}); "
        "import arrietty; before = set(sys.modules); import arrietty.cache_integrity; "
        "added = set(sys.modules) - before; "
        "assert not any(name == 'torch' or name.startswith('torch.') for name in added)"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
