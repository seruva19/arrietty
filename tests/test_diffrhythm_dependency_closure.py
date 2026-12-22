"""The shipped lyric front end imports every supported language eagerly."""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import pytest


def test_diffrhythm_extra_declares_eager_lyric_frontend_dependencies() -> None:
    try:
        import tomllib
    except ModuleNotFoundError:
        tomllib = pytest.importorskip("tomli")

    root = Path(__file__).resolve().parents[1]
    extras = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]["optional-dependencies"]
    vendor = root / "vendor" / "DiffRhythm"
    sources = [
        *sorted((vendor / "g2p" / "g2p").glob("*.py")),
        vendor / "g2p" / "g2p_generation.py",
        vendor / "g2p" / "utils" / "g2p.py",
        vendor / "g2p" / "utils" / "front_utils.py",
        vendor / "thirdparty" / "LangSegment" / "LangSegment.py",
    ]
    imported = set()
    for source in sources:
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".", 1)[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                imported.add(node.module.split(".", 1)[0])

    internal = {"g2p", "thirdparty"}
    external = imported - sys.stdlib_module_names - internal
    distributions = {
        "numpy": "numpy", "torch": "torch", "transformers": "transformers",
        "tokenizers": "transformers", "tqdm": "accelerate",
        "jieba": "jieba", "cn2an": "cn2an", "pypinyin": "pypinyin",
        "onnxruntime": "onnxruntime", "phonemizer": "phonemizer",
        "inflect": "inflect", "py3langid": "py3langid",
        "unidecode": "unidecode",
    }
    assert external <= distributions.keys(), "Unreviewed eager lyric import: " + repr(
        external - distributions.keys()
    )

    def names(requirements):
        return {re.split(r"[<>=!~;\[ ]", item, maxsplit=1)[0].lower().replace("_", "-")
                for item in requirements}

    declared = names(extras["diffrhythm"])
    shared = names(extras["train"])
    required_direct = {"jieba", "cn2an", "pypinyin", "onnxruntime", "phonemizer", "inflect", "py3langid"}
    assert required_direct <= external
    assert required_direct | {"espeakng-loader"} <= declared
    assert "phonemizer>=3.4,<4" in extras["diffrhythm"]
    assert "espeakng-loader==0.2.4" in extras["diffrhythm"]
    assert {distributions[module] for module in external} <= declared | shared

    # The selected DiT uses Llama attention.
    dit = ast.parse((vendor / "model" / "dit.py").read_text(encoding="utf-8"))
    assert any(isinstance(node, ast.ImportFrom)
               and node.module == "transformers.models.llama.modeling_llama"
               and any(alias.name == "LlamaDecoderLayer" for alias in node.names)
               for node in dit.body)
    selected = next(node for node in dit.body if isinstance(node, ast.ClassDef) and node.name == "DiT")
    blocks = next(node for node in ast.walk(selected) if isinstance(node, ast.Assign)
                  and any(isinstance(target, ast.Attribute) and target.attr == "transformer_blocks"
                          for target in node.targets))
    assert any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
               and node.func.id == "LlamaDecoderLayer" for node in ast.walk(blocks.value))
    expected = ["q_proj", "k_proj", "v_proj", "o_proj"]
    backend = ast.parse((root / "src/arrietty/model_backends/diffrhythm.py").read_text(encoding="utf-8"))
    targets = next(node.value for node in backend.body if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "ADAPTER_TARGETS"
                           for target in node.targets))
    assert ast.literal_eval(targets).split(",") == expected
    import json
    import yaml
    for name in ("example.yaml", "variant-diffrhythm-1-2-full.yaml"):
        payload = yaml.safe_load((root / "configs/diffrhythm" / name).read_text(encoding="utf-8"))
        assert payload["lora"]["target_modules"] == expected
    for name in ("workflow-training.json", "workflow-training-diffrhythm-1-2-full.json"):
        payload = json.loads((root / "configs/diffrhythm" / name).read_text(encoding="utf-8"))
        targets = [node["params"]["target_modules"].split(",") for node in payload["nodes"]
                   if node["type"] in {"lora_adapter", "adapter_targeting"}]
        assert targets == [expected, expected]


def test_lyric_dependencies_configure_packaged_library_before_backend(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from arrietty import diffrhythm_dependencies as dependencies
    from arrietty import packaged_espeak

    # This control checks configuration order; verified relocation has its own tests.
    monkeypatch.setattr(packaged_espeak, "_DATA_PATH_BYTES", 10000)

    library = tmp_path / "library"; library.write_bytes(b"fixture")
    data = tmp_path / "data"; data.mkdir()
    calls = []
    wrapper = SimpleNamespace(
        set_library=lambda path: calls.append(("library", path)),
        set_data_path=lambda path: calls.append(("data", path)),
    )

    class Backend:
        def __init__(self, language):
            assert calls[:2] == [("library", str(library)), ("data", str(data))]
            calls.append(("backend", language))

        def phonemize(self, text, **kwargs):
            calls.append(("phonemize", text, kwargs)); return ["l a"]

    modules = {name: SimpleNamespace() for name in dependencies.LYRIC_IMPORTS}
    modules.update({
        "espeakng_loader": SimpleNamespace(get_library_path=lambda: str(library), get_data_path=lambda: str(data)),
        "phonemizer.backend.espeak.wrapper": SimpleNamespace(EspeakWrapper=wrapper),
        "phonemizer.backend": SimpleNamespace(EspeakBackend=Backend),
    })
    monkeypatch.setattr(dependencies, "importlib", SimpleNamespace(import_module=modules.__getitem__))
    monkeypatch.setattr(packaged_espeak, "importlib", SimpleNamespace(import_module=modules.__getitem__))
    result = dependencies.prepare_diffrhythm_lyric_dependencies()
    assert result == {"library": str(library), "data": str(data), "languages": list(dependencies.LYRIC_LANGUAGES)}
    assert [x[1] for x in calls if x[0] == "backend"] == list(dependencies.LYRIC_LANGUAGES)
    assert calls[-1] == ("phonemize", ["la"], {"njobs": 1})


def test_missing_lyric_dependency_fails_before_assets(monkeypatch):
    from arrietty import diffrhythm_dependencies as dependencies
    from arrietty.config_base import ConfigError
    from types import SimpleNamespace

    def missing(name):
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(dependencies, "importlib", SimpleNamespace(import_module=missing))
    with pytest.raises(ConfigError, match="No model asset download was attempted"):
        dependencies.prepare_diffrhythm_lyric_dependencies()

    root = Path(__file__).resolve().parents[1]
    tree = ast.parse((root / "src/arrietty/training/diffrhythm_runtime.py").read_text(encoding="utf-8"))
    load = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "load_diffrhythm")
    calls = [node for node in ast.walk(load) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)]
    prepare = next(node.lineno for node in calls if node.func.id == "prepare_diffrhythm_lyric_dependencies")
    assets = next(node.lineno for node in calls if node.func.id == "_ensure_diffrhythm_assets")
    assert prepare < assets


@pytest.mark.parametrize("failure", ["library", "data", "backend", "empty"])
def test_packaged_espeak_failure_is_reported(tmp_path, monkeypatch, failure):
    from types import SimpleNamespace
    from arrietty import diffrhythm_dependencies as dependencies
    from arrietty import packaged_espeak
    monkeypatch.setattr(packaged_espeak, "_DATA_PATH_BYTES", 10000)
    from arrietty.config_base import ConfigError

    library = tmp_path / "library"
    data = tmp_path / "data"
    if failure != "library":
        library.write_bytes(b"fixture")
    if failure != "data":
        data.mkdir()

    def backend(_language):
        if failure == "backend":
            raise RuntimeError("fixture library initialization failed")
        return SimpleNamespace(phonemize=lambda *_args, **_kwargs: [""])

    modules = {name: SimpleNamespace() for name in dependencies.LYRIC_IMPORTS}
    modules.update({
        "espeakng_loader": SimpleNamespace(get_library_path=lambda: str(library), get_data_path=lambda: str(data)),
        "phonemizer.backend.espeak.wrapper": SimpleNamespace(EspeakWrapper=SimpleNamespace(set_library=lambda _path: None, set_data_path=lambda _path: None)),
        "phonemizer.backend": SimpleNamespace(EspeakBackend=backend),
    })
    monkeypatch.setattr(dependencies, "importlib", SimpleNamespace(import_module=modules.__getitem__))
    monkeypatch.setattr(packaged_espeak, "importlib", SimpleNamespace(import_module=modules.__getitem__))
    with pytest.raises(ConfigError, match="No model asset download was attempted"):
        dependencies.prepare_diffrhythm_lyric_dependencies()


def test_lyric_dependencies_use_shared_relocated_data_before_all_locales(monkeypatch):
    from types import SimpleNamespace
    from arrietty import diffrhythm_dependencies as dependencies

    calls = []
    relocated = {"library": "packaged-library", "data": "private-short-data"}

    def configure():
        calls.append("configured")
        return relocated

    class Backend:
        def __init__(self, language):
            assert calls[0] == "configured"
            calls.append(language)

        def phonemize(self, texts, **options):
            assert texts == ["la"] and options == {"njobs": 1}
            return ["l a"]

    modules = {name: SimpleNamespace() for name in dependencies.LYRIC_IMPORTS}
    modules["phonemizer.backend"] = SimpleNamespace(EspeakBackend=Backend)
    monkeypatch.setattr(dependencies, "configure_packaged_espeak", configure)
    monkeypatch.setattr(dependencies, "importlib", SimpleNamespace(import_module=modules.__getitem__))
    result = dependencies.prepare_diffrhythm_lyric_dependencies()
    assert calls == ["configured", *dependencies.LYRIC_LANGUAGES]
    assert result == {**relocated, "languages": list(dependencies.LYRIC_LANGUAGES)}


def test_full_tokenizer_import_graph_dependencies_declared():
    """Importing infer_utils also executes model/__init__ and Trainer's imports."""
    try:
        import tomllib
    except ModuleNotFoundError:
        tomllib = pytest.importorskip("tomli")

    root = Path(__file__).resolve().parents[1]
    vendor = root / "vendor/DiffRhythm"
    modules = {}
    for path in vendor.rglob("*.py"):
        parts = list(path.relative_to(vendor).with_suffix("").parts)
        if parts[-1] == "__init__": parts.pop()
        modules[".".join(parts)] = path
    local_roots = {name.split(".")[0] for name in modules}
    pending = ["infer.infer_utils", "g2p.g2p_generation"]
    visited, external = set(), set()

    class EagerImports(ast.NodeVisitor):
        def __init__(self, package):
            self.package = package

        def visit_FunctionDef(self, node):
            pass

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_If(self, node):
            if isinstance(node.test, ast.Compare) and isinstance(node.test.left, ast.Name) and node.test.left.id == "__name__":
                return
            self.generic_visit(node)

        def add(self, module):
            if not module: return
            top = module.split(".")[0]
            if top not in local_roots:
                external.add(top)
                return
            parts = module.split(".")
            pending.extend(".".join(parts[:i]) for i in range(1, len(parts) + 1) if ".".join(parts[:i]) in modules)

        def visit_Import(self, node):
            for alias in node.names: self.add(alias.name)

        def visit_ImportFrom(self, node):
            if node.level:
                prefix = self.package.split(".")[:len(self.package.split(".")) - node.level + 1]
                module = ".".join([*prefix, *([node.module] if node.module else [])])
            else:
                module = node.module or ""
            self.add(module)
            for alias in node.names:
                child = module + "." + alias.name
                if child in modules: self.add(child)

    while pending:
        module = pending.pop()
        if module in visited: continue
        visited.add(module)
        path = modules[module]
        package = module if path.name == "__init__.py" else module.rpartition(".")[0]
        EagerImports(package).visit(ast.parse(path.read_text(encoding="utf-8")))
    assert {"infer.infer_utils", "model", "model.trainer", "dataset.dataset", "g2p.g2p_generation"} <= visited
    assert "wandb" in external
    external -= sys.stdlib_module_names
    # tokenizers and tqdm are required dependencies of these declared providers.
    distributions = {"tokenizers": "transformers", "tqdm": "accelerate"}
    distributions.update({name: name.replace("_", "-") for name in (
        "numpy", "torch", "torchaudio", "transformers", "librosa", "muq", "mutagen", "huggingface_hub",
        "x_transformers", "torchdiffeq", "ema_pytorch", "accelerate", "wandb", "jieba", "cn2an",
        "pypinyin", "onnxruntime", "phonemizer", "inflect", "py3langid", "unidecode")})
    assert external <= distributions.keys(), "Unreviewed eager import: " + repr(external - distributions.keys())
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    extra = project["optional-dependencies"]
    declared = {re.split(r"[<>=!~;\[ ]", item, maxsplit=1)[0].lower().replace("_", "-")
                for item in [*project["dependencies"], *extra["train"], *extra["diffrhythm"]]}
    assert {distributions[name] for name in external} <= declared
    assert "wandb" in {re.split(r"[<>=!~;\[ ]", item, maxsplit=1)[0].lower() for item in extra["diffrhythm"]}
