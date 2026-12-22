from __future__ import annotations

import hashlib
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
import stat
import textwrap
import time
import zipfile
from pathlib import Path

import pytest

from arrietty import diffsinger_assets as assets


def _zip(entries: list[tuple[str, bytes]], *, symlink: str | None = None, encrypted: str | None = None) -> bytes:
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_STORED) as bundle:
        for name, body in entries:
            info = zipfile.ZipInfo(name)
            if name == symlink:
                info.create_system = 3
                info.external_attr = (stat.S_IFLNK | 0o777) << 16
            if name == encrypted:
                info.flag_bits |= 0x1
            bundle.writestr(info, body)
    return stream.getvalue()


def _pins(specs: list[tuple[str, list[tuple[str, str, bytes]]]]) -> tuple[assets.ArchivePin, ...]:
    result = []
    for archive_name, members in specs:
        body = _zip([(name, data) for name, _target, data in members])
        member_pins = tuple(
            assets.MemberPin(target.removesuffix(".ckpt"), name, target, len(data), hashlib.sha256(data).hexdigest())
            for name, target, data in members
        )
        result.append(assets.ArchivePin(archive_name, f"https://example.invalid/{archive_name}?secret=no#fragment",
                                        len(body), hashlib.sha256(body).hexdigest(), len(members), member_pins))
    return tuple(result)


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


def _opener_for(pins: tuple[assets.ArchivePin, ...], calls: list[str]):
    bodies = {
        pin.url: _zip([(member.name, member.target.encode()) for member in pin.members]) for pin in pins
    }
    # Tests use target bytes as fixture member bytes.
    def opener(request, timeout):
        assert timeout == 120
        calls.append(request.full_url)
        return _Response(bodies[request.full_url])
    return opener


def _fixture_pins() -> tuple[assets.ArchivePin, ...]:
    return _pins([
        ("0228_opencpop_ds100_rel.zip", [("model_ckpt_steps_160000.ckpt", "acoustic.ckpt", b"acoustic.ckpt")]),
        ("0102_xiaoma_pe.zip", [("model_ckpt_steps_60000.ckpt", "pitch.ckpt", b"pitch.ckpt")]),
        ("0109_hifigan_bigpopcs_hop128.zip", [("model_ckpt_steps_280000.ckpt", "vocoder.ckpt", b"vocoder.ckpt"),
                   ("config.yaml", "config.yaml", b"config.yaml")]),
    ])


@pytest.fixture
def publisher(monkeypatch):
    pins = _fixture_pins()
    monkeypatch.setattr(assets, "ARCHIVES", pins)
    return pins


def _staging_directories(parent: Path, target_name: str) -> list[Path]:
    return [
        path for path in parent.glob(f".{target_name}.diffsinger-*")
        if path.is_dir()
    ]


@pytest.mark.skipif(not assets._secure_publication_supported(), reason="secure publication is Linux-only")
def test_publish_integrity_provenance_cleanup_and_read_only_reuse(tmp_path: Path, publisher):
    calls: list[str] = []
    root = tmp_path / "diffsinger"
    result = assets.publish_diffsinger_assets(root, opener=_opener_for(publisher, calls))
    assert Path(result["root"]) == root
    assert calls == [pin.url for pin in publisher]
    assert sorted(path.name for path in root.iterdir()) == [assets.PROVENANCE_FILE, "acoustic.ckpt", "config.yaml", "pitch.ckpt", "vocoder.ckpt"]
    provenance = json.loads((root / assets.PROVENANCE_FILE).read_text())
    assert provenance["weight_license"] == "unknown"
    assert provenance["training_data_rights"] == "unknown"
    assert provenance["runtime_completeness"] == "not established by this publisher"
    assert all("?" not in row["url"] and "#" not in row["url"] for row in provenance["archives"])
    assert not _staging_directories(tmp_path, "diffsinger")
    assets.publish_diffsinger_assets(root, opener=lambda *_a, **_k: pytest.fail("network used for valid reuse"))
    receipts = list(tmp_path.glob(".diffsinger.diffsinger-receipt-*.json"))
    assert receipts
    assert all(json.loads(receipt.read_text())["state"] for receipt in receipts)


@pytest.mark.skipif(not assets._secure_publication_supported(), reason="secure publication is Linux-only")
def test_offline_publication_completes_from_runtime_worker_thread(tmp_path: Path, publisher):
    calls: list[str] = []
    root = tmp_path / "diffsinger"
    with ThreadPoolExecutor(max_workers=1) as executor:
        result = executor.submit(
            assets.publish_diffsinger_assets, root, opener=_opener_for(publisher, calls)
        ).result(timeout=10)
    assert Path(result["root"]) == root
    assert calls == [pin.url for pin in publisher]
    assert assets.verify_diffsinger_assets(root)["publication_nonce"] == result["publication_nonce"]
    assert not _staging_directories(tmp_path, "diffsinger")
    receipts = list(tmp_path.glob(".diffsinger.diffsinger-receipt-*.json"))
    assert len(receipts) == 1
    assert json.loads(receipts[0].read_text())["state"]


def test_production_worker_thread_delegates_to_main_process(tmp_path: Path, monkeypatch):
    root = tmp_path / "diffsinger"
    calls: list[Path] = []
    monkeypatch.setattr(
        assets, "_publish_in_main_process",
        lambda path: calls.append(Path(path)) or {"root": str(path), "publication_nonce": "child"},
    )
    with ThreadPoolExecutor(max_workers=1) as executor:
        result = executor.submit(assets.publish_diffsinger_assets, root).result(timeout=10)
    assert calls == [root.absolute()]
    assert result["publication_nonce"] == "child"


def test_production_pins_are_the_measured_four_file_identity():
    assert [(a.name, a.exact_bytes, a.sha256, a.member_count) for a in assets.ARCHIVES] == [
        ("0228_opencpop_ds100_rel.zip", 398609858, "4163e444186e2a0590c545c12d15c173b32436e61abe3a431f2309994d7ce44b", 209),
        ("0102_xiaoma_pe.zip", 35803857, "d95b7411635978ad8b368c712e722844837e20122f0fa42d148e17e5e90c571c", 2),
        ("0109_hifigan_bigpopcs_hop128.zip", 942677198, "c4885de839b05f408b9362e77cd9818f0158e2ec91f338399d6def27f23d778d", 2),
    ]
    members = [(m.name, m.target, m.exact_bytes, m.sha256) for a in assets.ARCHIVES for m in a.members]
    assert members == [
        ("model_ckpt_steps_160000.ckpt", "acoustic.ckpt", 392117433, "bce52abc040007553ab324fe2aa93f752ad70612bd775e28e15cc0e1a4e63e5b"),
        ("model_ckpt_steps_60000.ckpt", "pitch.ckpt", 39141959, "1863f12324e43783089ab933edeeb969106b851e30d71019ebbaa9b82099d82a"),
        ("model_ckpt_steps_280000.ckpt", "vocoder.ckpt", 1016324099, "b6a695ec08214ac118ca596645c635b96c2c60271f93ed00437f8fdb021eee8c"),
        ("config.yaml", "config.yaml", 4361, "da37dda2c0a3a3a510cb875827ee30de41627ec991ffdc9dcb2d4d1206fe3388"),
    ]
    assert all("1512000" not in member[0] for member in members)


@pytest.mark.parametrize("name", ["../escape", "/absolute", "C:/drive", "dir\\file", "a/./b", "a//b"])
def test_zip_traversal_is_rejected(name: str):
    body = _zip([(name, b"x")])
    pin = assets.MemberPin("x", name, "x", 1, hashlib.sha256(b"x").hexdigest())
    archive = assets.ArchivePin("x.zip", "https://example.invalid/x", len(body), hashlib.sha256(body).hexdigest(), 1, (pin,))
    with zipfile.ZipFile(io.BytesIO(body)) as bundle, pytest.raises(RuntimeError, match="Unsafe"):
        assets._validate_zip(archive, bundle)


def test_extraneous_link_encrypted_duplicate_and_expansion_are_rejected(monkeypatch):
    pin = assets.MemberPin("x", "x", "x", 1, hashlib.sha256(b"x").hexdigest())
    archive = assets.ArchivePin("x.zip", "u", 0, "0" * 64, 1, (pin,))
    for body, message in [(_zip([("evil.py", b"x")]), "Unreviewed"), (_zip([("x", b"x")], symlink="x"), "Linked")]:
        with zipfile.ZipFile(io.BytesIO(body)) as bundle, pytest.raises(RuntimeError, match=message):
            assets._validate_zip(archive, bundle)
    encrypted = zipfile.ZipInfo("x")
    encrypted.flag_bits = 0x1
    encrypted.file_size = 1
    class _EncryptedBundle:
        def infolist(self):
            return [encrypted]
    with pytest.raises(RuntimeError, match="Encrypted"):
        assets._validate_zip(archive, _EncryptedBundle())
    duplicate = _zip([("x", b"x"), ("x", b"x")])
    archive2 = assets.ArchivePin("x.zip", "u", 0, "0" * 64, 2, (pin,))
    with zipfile.ZipFile(io.BytesIO(duplicate)) as bundle, pytest.raises(RuntimeError, match="duplicate"):
        assets._validate_zip(archive2, bundle)
    wrong_count = assets.ArchivePin("x.zip", "u", 0, "0" * 64, 2, (pin,))
    with zipfile.ZipFile(io.BytesIO(_zip([("x", b"x")]))) as bundle, pytest.raises(RuntimeError, match="member count"):
        assets._validate_zip(wrong_count, bundle)
    upper = assets.MemberPin("upper", "X", "upper", 1, hashlib.sha256(b"x").hexdigest())
    collision = assets.ArchivePin("x.zip", "u", 0, "0" * 64, 2, (pin, upper))
    with zipfile.ZipFile(io.BytesIO(_zip([("x", b"x"), ("X", b"x")]))) as bundle, pytest.raises(RuntimeError, match="duplicate"):
        assets._validate_zip(collision, bundle)
    monkeypatch.setattr(assets, "MAX_EXPANDED_BYTES", 0)
    with zipfile.ZipFile(io.BytesIO(_zip([("x", b"x")]))) as bundle, pytest.raises(RuntimeError, match="expansion"):
        assets._validate_zip(archive, bundle)


def test_stream_exact_rejects_short_oversize_and_hash_mismatch():
    digest = hashlib.sha256(b"abc").hexdigest()
    for body, size, expected in [(b"ab", 3, digest), (b"abcd", 3, digest), (b"abc", 3, "0" * 64)]:
        with pytest.raises(RuntimeError, match="DiffSinger"):
            assets._stream_exact(io.BytesIO(body), io.BytesIO(), size, expected, "fixture")


def test_production_extra_whitelist_accepts_only_measured_shapes():
    acoustic, pitch, vocoder = assets.ARCHIVES
    def info(name):
        return zipfile.ZipInfo(name)
    assert assets._allowed_extra(acoustic, info("config.yaml"))
    assert assets._allowed_extra(acoustic, info("generated_160000_"))
    assert assets._allowed_extra(acoustic, info("generated_160000_/example.wav"))
    assert assets._allowed_extra(pitch, info("config.yaml"))
    assert assets._allowed_extra(vocoder, info("model_ckpt_steps_280000.ckpt"))
    for archive in assets.ARCHIVES:
        assert not assets._allowed_extra(archive, info("history/source.py"))


def test_pinned_generated_directory_is_accepted_without_being_selected():
    selected = assets.MemberPin("acoustic", "model_ckpt_steps_160000.ckpt", "acoustic.ckpt", 1,
                                hashlib.sha256(b"x").hexdigest())
    archive = assets.ArchivePin("0228_opencpop_ds100_rel.zip", "u", 0, "0" * 64, 3, (selected,))
    body = _zip([("generated_160000_/", b""), ("generated_160000_/example.wav", b"wav"),
                 (selected.name, b"x")])
    with zipfile.ZipFile(io.BytesIO(body)) as bundle:
        result = assets._validate_zip(archive, bundle)
    assert set(result) == {selected.name}


@pytest.mark.parametrize("name,body,mode,message", [
    ("generated_160000_/", b"payload", 0, "Unreviewed"),
    ("generated_160000_/", b"", stat.S_IFREG, "directory type"),
    ("generated_160000_/", b"", stat.S_IFLNK, "Linked"),
    ("wrong/", b"", stat.S_IFDIR, "Unreviewed"),
    ("generated_160000_", b"", stat.S_IFDIR, "directory type"),
    ("generated_160000_/../", b"", stat.S_IFDIR, "Unsafe"),
])
def test_generated_directory_rejects_payload_wrong_type_links_and_unreviewed_names(name, body, mode, message):
    selected = assets.MemberPin("acoustic", "model_ckpt_steps_160000.ckpt", "acoustic.ckpt", 1,
                                hashlib.sha256(b"x").hexdigest())
    archive = assets.ArchivePin("0228_opencpop_ds100_rel.zip", "u", 0, "0" * 64, 2, (selected,))
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_STORED) as bundle:
        entry = zipfile.ZipInfo(name)
        entry.create_system = 3
        entry.external_attr = (mode | 0o700) << 16
        bundle.writestr(entry, body)
        bundle.writestr(selected.name, b"x")
    with zipfile.ZipFile(io.BytesIO(stream.getvalue())) as bundle, pytest.raises(RuntimeError, match=message):
        assets._validate_zip(archive, bundle)


def test_generated_directory_collision_and_duplicate_are_rejected():
    selected = assets.MemberPin("acoustic", "model_ckpt_steps_160000.ckpt", "acoustic.ckpt", 1,
                                hashlib.sha256(b"x").hexdigest())
    archive = assets.ArchivePin("0228_opencpop_ds100_rel.zip", "u", 0, "0" * 64, 3, (selected,))
    for other in ("generated_160000_/", "generated_160000_", "GENERATED_160000_/"):
        body = _zip([("generated_160000_/", b""), (other, b""), (selected.name, b"x")])
        with zipfile.ZipFile(io.BytesIO(body)) as bundle, pytest.raises(RuntimeError, match="duplicate"):
            assets._validate_zip(archive, bundle)


@pytest.mark.skipif(not assets._secure_publication_supported(), reason="secure publication is Linux-only")
def test_failure_and_cancellation_clean_owned_stage_and_keep_receipt(tmp_path: Path, publisher):
    root = tmp_path / "assets"
    def fail(*_args, **_kwargs):
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        assets.publish_diffsinger_assets(root, opener=fail)
    assert not root.exists()
    assert not _staging_directories(tmp_path, "assets")
    receipts = list(tmp_path.glob(".assets.diffsinger-receipt-*.json"))
    assert len(receipts) == 1 and json.loads(receipts[0].read_text())["state"] == "failed"


@pytest.mark.skipif(not assets._secure_publication_supported(), reason="secure publication is Linux-only")
def test_selected_member_digest_failure_cleans_stage(tmp_path: Path, publisher, monkeypatch):
    first = publisher[0]
    bad_member = assets.MemberPin(first.members[0].role, first.members[0].name, first.members[0].target,
                                  first.members[0].exact_bytes, "0" * 64)
    monkeypatch.setattr(assets, "ARCHIVES", (assets.ArchivePin(first.name, first.url, first.exact_bytes,
                            first.sha256, first.member_count, (bad_member,)), *publisher[1:]))
    with pytest.raises(RuntimeError, match="pinned bytes mismatch"):
        assets.publish_diffsinger_assets(tmp_path / "assets", opener=_opener_for(publisher, []))
    assert not _staging_directories(tmp_path, "assets")
    assert json.loads(next(tmp_path.glob(".assets.diffsinger-receipt-*.json")).read_text())["state"] == "failed"


@pytest.mark.skipif(not assets._secure_publication_supported(), reason="secure publication is Linux-only")
def test_concurrent_valid_winner_is_preserved(tmp_path: Path, publisher, monkeypatch):
    root = tmp_path / "assets"
    calls: list[str] = []
    winner = tmp_path / "independent-winner"
    assets.publish_diffsinger_assets(winner, opener=_opener_for(publisher, []))
    def race(parent_fd, source, destination):
        os.rename(winner, root)
        raise FileExistsError(destination)
    monkeypatch.setattr(assets, "_rename_noreplace", race)
    result = assets.publish_diffsinger_assets(root, opener=_opener_for(publisher, calls))
    assert Path(result["root"]) == root
    assets.verify_diffsinger_assets(root)


@pytest.mark.skipif(not assets._secure_publication_supported(), reason="secure publication is Linux-only")
def test_concurrent_foreign_winner_is_rejected_and_preserved(tmp_path: Path, publisher, monkeypatch):
    root = tmp_path / "assets"
    def race(_parent_fd, _source, destination):
        root.mkdir()
        (root / "foreign").write_text("keep")
        raise FileExistsError(destination)
    monkeypatch.setattr(assets, "_rename_noreplace", race)
    with pytest.raises(RuntimeError):
        assets.publish_diffsinger_assets(root, opener=_opener_for(publisher, []))
    assert (root / "foreign").read_text() == "keep"


@pytest.mark.skipif(not assets._secure_publication_supported(), reason="secure publication is Linux-only")
def test_foreign_existing_destination_and_stage_real_directory_substitution_fail_closed(tmp_path: Path, publisher, monkeypatch):
    root = tmp_path / "assets"
    root.mkdir()
    (root / "foreign").write_text("keep")
    with pytest.raises(RuntimeError):
        assets.publish_diffsinger_assets(root)
    assert (root / "foreign").read_text() == "keep"

    (root / "foreign").unlink()
    root.rmdir()
    original = assets._rename_noreplace
    def substitute(parent_fd, source, destination):
        stage = tmp_path / source.name
        held = tmp_path / "held-owned-stage"
        stage.rename(held)
        stage.mkdir()
        (stage / "foreign").write_text("keep")
        original(parent_fd, source, destination)
    monkeypatch.setattr(assets, "_rename_noreplace", substitute)
    with pytest.raises(RuntimeError, match="substituted publication"):
        assets.publish_diffsinger_assets(root, opener=_opener_for(publisher, []))
    assert not root.exists()
    quarantine = next(tmp_path.glob(".assets.diffsinger-foreign-*"))
    assert (quarantine / "foreign").read_text() == "keep"
    assert (tmp_path / "held-owned-stage").is_dir()


@pytest.mark.skipif(not assets._secure_publication_supported(), reason="secure publication is Linux-only")
def test_parent_replacement_is_rejected_without_touching_replacement(tmp_path: Path, publisher, monkeypatch):
    parent = tmp_path / "private"
    parent.mkdir(mode=0o700)
    moved = tmp_path / "moved-private"
    original = assets._download
    replaced = False
    def replace_parent(archive, descriptor, opener):
        nonlocal replaced
        original(archive, descriptor, opener)
        if not replaced:
            parent.rename(moved)
            parent.mkdir(mode=0o700)
            (parent / "foreign").write_text("keep")
            replaced = True
    monkeypatch.setattr(assets, "_download", replace_parent)
    with pytest.raises(RuntimeError, match="parent pathname changed"):
        assets.publish_diffsinger_assets(parent / "assets", opener=_opener_for(publisher, []))
    assert (parent / "foreign").read_text() == "keep"
    assert not _staging_directories(moved, "assets")
    receipts = list(moved.glob(".assets.diffsinger-receipt-*.json"))
    assert len(receipts) == 1
    assert json.loads(receipts[0].read_text())["state"]


@pytest.mark.skipif(not assets._secure_publication_supported(), reason="secure publication is Linux-only")
def test_real_subprocess_sigterm_cleans_stage_and_writes_receipt(tmp_path: Path):
    script = textwrap.dedent("""
        import hashlib, io, json, signal, sys, zipfile
        from pathlib import Path
        from arrietty import diffsinger_assets as a
        root, ready = map(Path, sys.argv[1:])
        body_io = io.BytesIO()
        with zipfile.ZipFile(body_io, 'w', zipfile.ZIP_STORED) as z: z.writestr('x', b'x')
        body = body_io.getvalue()
        a.ARCHIVES = (a.ArchivePin('x.zip', 'https://example.invalid/x', len(body), hashlib.sha256(body).hexdigest(), 1,
                      (a.MemberPin('x', 'x', 'x', 1, hashlib.sha256(b'x').hexdigest()),)),)
        class Response(io.BytesIO):
            def __enter__(self): return self
            def __exit__(self, *_): self.close()
        def opener(*_args, **_kwargs):
            ready.write_text('ready')
            signal.pause()
            return Response(body)
        a.publish_diffsinger_assets(root, opener=opener)
    """)
    root = tmp_path / "assets"
    ready = tmp_path / "ready"
    process = subprocess.Popen([sys.executable, "-c", script, str(root), str(ready)])
    deadline = time.monotonic() + 10
    while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
        time.sleep(0.02)
    assert ready.exists()
    process.terminate()
    process.communicate(timeout=10)
    assert process.returncode != 0
    assert not root.exists() and not _staging_directories(tmp_path, "assets")
    receipt = json.loads(next(tmp_path.glob(".assets.diffsinger-receipt-*.json")).read_text())
    assert receipt["state"] == "failed" and "PublicationTerminated" in receipt["detail"]


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFO verification is POSIX-only")
@pytest.mark.parametrize("fifo_name", ["x", assets.PROVENANCE_FILE])
def test_fifo_verification_fails_bounded_without_network_or_mutation(tmp_path: Path, fifo_name: str):
    root = tmp_path / "foreign-target"
    script = textwrap.dedent("""
        import hashlib, json, os, stat, sys, urllib.request
        from pathlib import Path
        from arrietty import diffsinger_assets as a
        root, fifo_name = Path(sys.argv[1]), sys.argv[2]
        body = b'x'
        a.ARCHIVES = (a.ArchivePin('x.zip', 'https://example.invalid/must-not-open', 1,
                      hashlib.sha256(body).hexdigest(), 1,
                      (a.MemberPin('x', 'x', 'x', 1, hashlib.sha256(body).hexdigest()),)),)
        urllib.request.urlopen = lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError('network used'))
        root.mkdir()
        nonce = 'fifo-negative'
        if fifo_name == 'x':
            os.mkfifo(root / 'x', 0o600)
            (root / a.PROVENANCE_FILE).write_text(json.dumps(a._provenance(nonce)))
        else:
            (root / 'x').write_bytes(body)
            os.mkfifo(root / a.PROVENANCE_FILE, 0o600)
        try:
            a.verify_diffsinger_assets(root)
        except RuntimeError:
            target = root / fifo_name
            assert stat.S_ISFIFO(os.lstat(target).st_mode)
            raise SystemExit(0)
        raise SystemExit(3)
    """)
    process = subprocess.Popen(
        [sys.executable, "-c", script, str(root), fifo_name],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        stdout, stderr = process.communicate()
        pytest.fail(f"FIFO verification blocked: stdout={stdout!r}, stderr={stderr!r}")
    assert process.returncode == 0, (stdout, stderr)
    assert stat.S_ISFIFO(os.lstat(root / fifo_name).st_mode)
