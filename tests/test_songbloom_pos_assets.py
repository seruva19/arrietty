from __future__ import annotations

import ast
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import threading
import types
import urllib.request
import zipfile

import pytest

from arrietty.config import ConfigError, RunConfig
import arrietty.songbloom_pos_assets as assets
from scripts.export_release import collect_release_files, EXTERNAL_SONGBLOOM_POS


@pytest.fixture(autouse=True)
def isolate_pos(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(assets, "_BUNDLED_POS", tmp_path / "no-bundled-model")
    monkeypatch.setattr(urllib.request, "urlopen", lambda *args, **kwargs: pytest.fail("unexpected network request"))


def _pin_model(monkeypatch: pytest.MonkeyPatch, payload: bytes) -> None:
    monkeypatch.setattr(assets, "POS_MODEL_SIZE", len(payload))
    monkeypatch.setattr(assets, "POS_MODEL_SHA256", hashlib.sha256(payload).hexdigest())


def _archive(payload: bytes) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("averaged_perceptron_tagger/", b"")
        archive.writestr(assets.POS_MEMBER, payload)
    return buffer.getvalue()


def _mock_download(monkeypatch: pytest.MonkeyPatch, payload: bytes) -> list[str]:
    archive = _archive(payload)
    _pin_model(monkeypatch, payload)
    monkeypatch.setattr(assets, "POS_ARCHIVE_SIZE", len(archive))
    monkeypatch.setattr(assets, "POS_ARCHIVE_SHA256", hashlib.sha256(archive).hexdigest())
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        monkeypatch.delenv(name, raising=False)
    calls = []

    class Response(io.BytesIO):
        def read(self, size=-1):
            assert 0 < size <= 64 * 1024
            return super().read(size)

    def urlopen(url, *, timeout):
        calls.append(url)
        assert timeout == 30
        return Response(archive)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return calls


def test_offline_override_is_verified_reused_and_never_downloaded(monkeypatch, tmp_path):
    payload = b"synthetic verified tagger"
    _pin_model(monkeypatch, payload)
    path = tmp_path / "override.pickle"
    path.write_bytes(payload)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    resolved, created = assets.provision_pos_model(tmp_path / "checkpoints", path, allow_download=True)
    assert resolved == path.resolve() and not created
    assert not (tmp_path / "checkpoints").exists()

    path.write_bytes(b"synthetic modified tagger")
    with pytest.raises(ConfigError, match="does not match"):
        assets.provision_pos_model(tmp_path / "checkpoints", path, allow_download=True)
    with pytest.raises(ConfigError, match="offline"):
        assets.provision_pos_model(tmp_path / "checkpoints", allow_download=True)
    assert not (tmp_path / "checkpoints").exists()


def test_bundled_legacy_model_is_reused_before_download(monkeypatch, tmp_path):
    payload = b"synthetic previously installed model"
    _pin_model(monkeypatch, payload)
    bundled = tmp_path / "old-install.pickle"
    bundled.write_bytes(payload)
    monkeypatch.setattr(assets, "_BUNDLED_POS", bundled)
    path, created = assets.provision_pos_model(tmp_path / "checkpoints", allow_download=True)
    assert path == bundled.resolve() and not created
    assert not (tmp_path / "checkpoints").exists()


def test_mocked_download_is_bounded_pinned_atomic_and_reused(monkeypatch, tmp_path):
    payload = b"synthetic model content" * 5000
    calls = _mock_download(monkeypatch, payload)
    root = tmp_path / "checkpoints"
    path, created = assets.provision_pos_model(root, allow_download=True)
    assert created and path.read_bytes() == payload
    assert calls == [assets.POS_ARCHIVE_URL]
    again, created_again = assets.provision_pos_model(root, allow_download=True)
    assert again == path and not created_again and len(calls) == 1
    assert not list(path.parent.glob(".songbloom-pos-*"))


def test_concurrent_preparations_reuse_one_verified_publication(monkeypatch, tmp_path):
    payload = b"synthetic concurrent model" * 1000
    calls = _mock_download(monkeypatch, payload)
    root = tmp_path / "checkpoints"
    barrier = threading.Barrier(2)
    results, errors = [], []
    def worker():
        try:
            barrier.wait(timeout=5)
            results.append(assets.provision_pos_model(root, allow_download=True))
        except BaseException as exc:
            errors.append(exc)
    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert all(not thread.is_alive() for thread in threads)
    assert not errors
    assert len(results) == 2 and {created for _, created in results} == {True, False}
    assert results[0][0] == results[1][0] and len(calls) == 1


def test_corrupt_archive_and_member_rejected_without_publication(monkeypatch, tmp_path):
    payload = b"synthetic model"
    _mock_download(monkeypatch, payload)
    monkeypatch.setattr(assets, "POS_ARCHIVE_SHA256", "0" * 64)
    with pytest.raises(ConfigError, match="archive does not match"):
        assets.provision_pos_model(tmp_path, allow_download=True)
    assert not (tmp_path / assets.POS_RELATIVE_PATH).exists()

    archive = _archive(payload)
    monkeypatch.setattr(assets, "POS_MODEL_SHA256", "f" * 64)
    with pytest.raises(ConfigError, match="invalid pinned member"):
        assets._verified_archive_member(archive)


def test_cancellation_during_member_read_and_staging_is_safe(monkeypatch, tmp_path):
    payload = b"synthetic" * 10000
    _mock_download(monkeypatch, payload)
    with pytest.raises(ConfigError, match="cancelled"):
        assets._verified_archive_member(_archive(payload), lambda: True)

    root = tmp_path / "checkpoints"
    destination = root / assets.POS_RELATIVE_PATH
    def cancelled():
        return destination.parent.exists() and bool(list(destination.parent.glob(".songbloom-pos-*")))
    with pytest.raises(ConfigError, match="cancelled"):
        assets.provision_pos_model(root, allow_download=True, cancel_requested=cancelled)
    assert not destination.exists()
    assert not list(destination.parent.glob(".songbloom-pos-*"))


def test_existing_invalid_managed_model_is_not_replaced(monkeypatch, tmp_path):
    _pin_model(monkeypatch, b"synthetic good")
    path = tmp_path / assets.POS_RELATIVE_PATH
    path.parent.mkdir(parents=True)
    path.write_bytes(b"synthetic bad")
    with pytest.raises(ConfigError, match="does not match"):
        assets.provision_pos_model(tmp_path, allow_download=True)
    assert path.read_bytes() == b"synthetic bad"


def test_checkpoint_preflight_requires_pos_and_respects_explicit_override(monkeypatch, tmp_path):
    from arrietty import checkpoints
    from arrietty.checkpoint_catalog import SONGBLOOM_SHARED_FILES
    root = tmp_path / "checkpoints"
    variant = "songbloom_full_150s"
    variant_dir = root / variant
    variant_dir.mkdir(parents=True)
    for name in (variant + ".yaml", variant + ".pt", *SONGBLOOM_SHARED_FILES):
        (variant_dir / name).write_bytes(b"synthetic fixture")
    assert checkpoints.missing_checkpoints(root, variant, backend="songbloom") == ["SongBloom English POS model"]
    with pytest.raises(ConfigError, match="enable checkpoint downloads"):
        assets.provision_pos_model(root, allow_download=False)

    payload = b"synthetic POS override"
    _pin_model(monkeypatch, payload)
    override = tmp_path / "user-pos.pickle"
    override.write_bytes(payload)
    config = types.SimpleNamespace(songbloom=types.SimpleNamespace(pos_model_path=override))
    assert checkpoints.missing_checkpoints(root, variant, backend="songbloom", config=config) == []


def _load_safe_pos(monkeypatch):
    nltk = types.ModuleType("nltk")
    nltk.__path__ = []
    tag = types.ModuleType("nltk.tag")
    tag.__path__ = []
    perceptron = types.ModuleType("nltk.tag.perceptron")
    perceptron.PerceptronTagger = type("UnusedFakeTagger", (), {})
    monkeypatch.setitem(sys.modules, "nltk", nltk)
    monkeypatch.setitem(sys.modules, "nltk.tag", tag)
    monkeypatch.setitem(sys.modules, "nltk.tag.perceptron", perceptron)
    package = types.ModuleType("cn_zh_g2p")
    package.__path__ = []
    monkeypatch.setitem(sys.modules, "cn_zh_g2p", package)
    path = Path(__file__).resolve().parents[1] / "src/arrietty/vendors/songbloom/g2p/cn_zh_g2p/safe_pos.py"
    spec = importlib.util.spec_from_file_location("cn_zh_g2p.safe_pos", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    package.safe_pos = module
    return module


def test_contexts_use_actual_alias_restore_and_isolate_threads(monkeypatch, tmp_path):
    module = _load_safe_pos(monkeypatch)
    monkeypatch.setattr(assets, "find_pos_model", lambda root, override: override)

    class Tagger:
        def __init__(self, path):
            self.path = path
        def tag(self, words):
            return str(self.path)

    monkeypatch.setattr(module, "_build_tagger", lambda path: Tagger(path))
    config = lambda path: types.SimpleNamespace(
        trainer=types.SimpleNamespace(checkpoints_dir=tmp_path),
        songbloom=types.SimpleNamespace(pos_model_path=path),
    )
    a, b = tmp_path / "a", tmp_path / "b"
    with assets.songbloom_pos_context(config(a)):
        assert module.pos_tag(["x"]) == str(a)
        with assets.songbloom_pos_context(config(b)):
            assert module.pos_tag(["x"]) == str(b)
        assert module.pos_tag(["x"]) == str(a)
        with pytest.raises(RuntimeError):
            with assets.songbloom_pos_context(config(b)):
                raise RuntimeError("synthetic failure")
        assert module.pos_tag(["x"]) == str(a)
    assert module._POS_PATH.get() is None and module._TAGGER.get() is None

    barrier = threading.Barrier(2)
    results = []
    def worker(path):
        with assets.songbloom_pos_context(config(path)):
            barrier.wait(timeout=5)
            results.append(module.pos_tag(["x"]))
    threads = [threading.Thread(target=worker, args=(path,)) for path in (a, b)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    assert all(not thread.is_alive() for thread in threads)
    assert set(results) == {str(a), str(b)}


def test_missing_pos_error_is_not_swallowed_by_g2p(monkeypatch):
    module = _load_safe_pos(monkeypatch)
    monkeypatch.setattr(module, "_build_tagger", lambda path: (_ for _ in ()).throw(FileNotFoundError()))
    with pytest.raises(module.SongBloomPOSAssetError):
        module.pos_tag(["synthetic"])
    for name in (
        "src/arrietty/vendors/songbloom/g2p/cn_zh_g2p/__init__.py",
        "vendor/SongBloom/SongBloom/g2p/cn_zh_g2p/__init__.py",
    ):
        source = Path(__file__).resolve().parents[1] / name
        tree = ast.parse(source.read_text(encoding="utf-8"))
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "language_to_phoneme")
        english = types.SimpleNamespace(text_normalize=lambda text: text, g2p=lambda text: module.pos_tag([text]))
        namespace = {"language_module_map": {"en": english}, "SongBloomPOSAssetError": module.SongBloomPOSAssetError}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
        with pytest.raises(module.SongBloomPOSAssetError):
            namespace["language_to_phoneme"]("synthetic", "en")


def test_config_and_graph_preserve_explicit_pos_path(tmp_path):
    payload = {"project_name": "synthetic", "output_dir": str(tmp_path), "dataset": {},
               "trainer": {"checkpoints_dir": str(tmp_path / "checkpoints")},
               "songbloom": {"pos_model_path": "local-pos.pickle"}}
    config = RunConfig.from_dict(payload, base_dir=tmp_path, validate=False)
    serialized = json.loads(json.dumps(config.to_dict()))
    restored = RunConfig.from_dict(serialized, base_dir=tmp_path, validate=False)
    assert restored.songbloom.pos_model_path == tmp_path / "local-pos.pickle"
    from arrietty.model_backends import songbloom
    nodes = songbloom.build_node_definitions(tmp_path, {"songbloom_checkpoints": str(tmp_path)})
    assert any(field["key"] == "pos_model_path" for field in nodes[songbloom.MODEL_NODE_TYPE]["fields"])
    compiled = {}
    songbloom.extend_compile_payload(compiled, model_node={"params": {"pos_model_path": "local-pos.pickle"}},
                                    optional_inputs={}, output_dir=tmp_path)
    assert compiled["songbloom"]["pos_model_path"] == "local-pos.pickle"


def test_worker_process_rebinds_serialized_config_without_network(monkeypatch, tmp_path):
    payload = b"synthetic worker asset"
    path = tmp_path / "worker-pos.pickle"
    path.write_bytes(payload)
    config = RunConfig.from_dict({"project_name": "synthetic", "output_dir": str(tmp_path), "dataset": {},
                                  "trainer": {"checkpoints_dir": str(tmp_path / "checkpoints")},
                                  "songbloom": {"pos_model_path": str(path)}},
                                 base_dir=tmp_path, validate=False)
    package = tmp_path / "cn_zh_g2p"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    actual_safe_pos = Path(__file__).resolve().parents[1] / "src/arrietty/vendors/songbloom/g2p/cn_zh_g2p/safe_pos.py"
    (package / "safe_pos.py").write_bytes(actual_safe_pos.read_bytes())
    code = """
import hashlib, json, sys, types
from pathlib import Path
from arrietty.config import RunConfig
import arrietty.songbloom_pos_assets as a
data=json.load(sys.stdin); config=RunConfig.from_dict(data['config'], validate=False)
a.POS_MODEL_SIZE=data['size']; a.POS_MODEL_SHA256=data['sha']
nltk=types.ModuleType('nltk'); nltk.__path__=[]
tag=types.ModuleType('nltk.tag'); tag.__path__=[]
perceptron=types.ModuleType('nltk.tag.perceptron'); perceptron.PerceptronTagger=type('Unused', (), {})
sys.modules['nltk']=nltk; sys.modules['nltk.tag']=tag; sys.modules['nltk.tag.perceptron']=perceptron
assert 'cn_zh_g2p.safe_pos' not in sys.modules
with a.songbloom_pos_context(config):
    import cn_zh_g2p.safe_pos as pos
    print(str(pos._POS_PATH.get()))
assert pos._POS_PATH.get() is None
"""
    import os
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(tmp_path), str(Path(__file__).resolve().parents[1] / "src")))
    env["HF_HUB_OFFLINE"] = "1"
    result = subprocess.run([sys.executable, "-c", code], input=json.dumps({"config": config.to_dict(),
                            "size": len(payload), "sha": hashlib.sha256(payload).hexdigest()}),
                            text=True, capture_output=True, env=env, timeout=30, check=True)
    assert result.stdout.strip() == str(path.resolve())


def test_existing_early_errors_precede_pos_resolution(tmp_path):
    root = Path(__file__).resolve().parents[1]
    cases = (
        ("src/arrietty/training/songbloom.py", "train_songbloom_lora", "_train_songbloom_with_pos",
         types.SimpleNamespace(dataset=types.SimpleNamespace(manifest_csv=None)), "dataset.manifest_csv"),
        ("src/arrietty/training/songbloom_generate.py", "generate_songbloom", "_generate_songbloom_with_pos",
         types.SimpleNamespace(eval=types.SimpleNamespace(adapter_path=tmp_path / "missing-adapter")), "eval.adapter_path"),
    )
    for name, function_name, delegate_name, config, message in cases:
        tree = ast.parse((root / name).read_text(encoding="utf-8"))
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == function_name)
        function.returns = None
        for arg in function.args.args + function.args.kwonlyargs:
            arg.annotation = None
        namespace = {"ConfigError": ConfigError, "Path": Path,
                     delegate_name: lambda *args, **kwargs: pytest.fail("POS resolution ran before validation")}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(root / name), "exec"), namespace)
        with pytest.raises(ConfigError, match=message):
            namespace[function_name](config, run_dir=tmp_path, log_event=lambda *args: None,
                                     update_metrics=lambda *args: None)


def test_release_policy_excludes_only_the_pos_bodies(tmp_path):
    names = sorted(EXTERNAL_SONGBLOOM_POS)
    for name in names + ["src/arrietty/vendors/songbloom/g2p/cn_zh_g2p/safe_pos.py"]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic", encoding="utf-8")
    selected = collect_release_files(tmp_path, names + ["src/arrietty/vendors/songbloom/g2p/cn_zh_g2p/safe_pos.py"])
    assert [name for name, _ in selected] == ["src/arrietty/vendors/songbloom/g2p/cn_zh_g2p/safe_pos.py"]


def test_vendor_build_policy_excludes_exact_pos_assets():
    root = Path(__file__).resolve().parents[1]
    tree = ast.parse((root / "setup.py").read_text(encoding="utf-8"))
    names = {"_EXTERNAL_SONGBLOOM_POS", "_VENDOR_EXCLUDED_PREFIXES", "_OWN_EXAMPLE_PINS", "_PINNED_VENDOR_CONFIGS"}
    assignments = [node for node in tree.body if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id in names for target in node.targets)]
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                    and node.name == "_release_vendor_path_allowed")
    namespace = {"Path": Path}
    exec(compile(ast.Module(body=assignments + [function], type_ignores=[]), str(root / "setup.py"), "exec"), namespace)
    allowed = namespace["_release_vendor_path_allowed"]
    vendor_files = [Path(name) for name in EXTERNAL_SONGBLOOM_POS if name.startswith("vendor/")]
    assert len(vendor_files) == 2 and all(not allowed(path) for path in vendor_files)
    assert allowed(Path("vendor/SongBloom/SongBloom/g2p/cn_zh_g2p/safe_pos.py"))


def test_stale_build_pos_body_is_refused_and_preserved(tmp_path):
    root = Path(__file__).resolve().parents[1]
    tree = ast.parse((root / "setup.py").read_text(encoding="utf-8"))
    assignment = next(node for node in tree.body if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == "_EXTERNAL_SONGBLOOM_POS" for target in node.targets))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "VerifiedBuildPy")
    class BuildPy:
        pass
    namespace = {"Path": Path, "build_py": BuildPy, "__file__": str(tmp_path / "setup.py"),
                 "_EXTERNAL_SONGBLOOM_POS": ast.literal_eval(assignment.value)}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(root / "setup.py"), "exec"), namespace)
    instance = namespace["VerifiedBuildPy"]()
    instance.build_lib = str(tmp_path / "build")
    stale = tmp_path / "build/arrietty/vendors/songbloom/g2p/cn_zh_g2p/nltk_data/taggers/averaged_perceptron_tagger/averaged_perceptron_tagger.pickle"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"synthetic stale data")
    with pytest.raises(RuntimeError, match="stale SongBloom POS"):
        instance.run()
    assert stale.read_bytes() == b"synthetic stale data"
