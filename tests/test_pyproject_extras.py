from __future__ import annotations

import json
import re
try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib
from pathlib import Path

from packaging.requirements import Requirement

from arrietty.production_specs import BACKEND_PRODUCTION_SPECS


IMPORT_TO_DISTRIBUTION = {
    "audiotools": "descript-audiotools",
    "dac": "descript-audio-codec",
    "dora": "dora-search",
    "decord": "decord2",
    "gin": "gin-config",
    "local_attention": "local-attention",
    "sklearn": "scikit-learn",
    "ema_pytorch": "ema-pytorch",
    "pytorch_lightning": "pytorch-lightning",
    "note_seq": "note-seq",
    "PIL": "pillow",
    "pretty_midi": "pretty-midi",
    "progressbar": "progressbar2",
    "swift": "ms-swift",
    "vector_quantize_pytorch": "vector-quantize-pytorch",
    "x_transformers": "x-transformers",
    "taming": "taming-transformers-rom1504",
    "yaml": "pyyaml",
    "torch_complex": "torch-complex",
    "skimage": "scikit-image",
    "einops_exts": "einops-exts",
    "alias_free_torch": "alias-free-torch",
    "hydra": "hydra-core",
    "huggingface_hub": "huggingface-hub",
    "absl": "absl-py",
    "faiss": "faiss-cpu",
    "remi_z": "remi-z",
    "rotary_embedding_torch": "rotary-embedding-torch",
    "importlib_resources": "importlib-resources",
    "pytorch_memlab": "pytorch-memlab",
}


def _distribution(requirement: str) -> str:
    return re.split(r"\s+@\s+|[<>=!;\[]", requirement, maxsplit=1)[0].strip().lower()


def _extra_distributions(extras: dict[str, list[str]], name: str) -> set[str]:
    pending = {name}
    seen = set()
    distributions = set()
    while pending:
        extra = pending.pop()
        seen.add(extra)
        for requirement in map(Requirement, extras[extra]):
            if requirement.name == "arrietty":
                pending.update(requirement.extras - seen)
            else:
                distributions.add(requirement.name.lower())
    return distributions


def test_backend_extras_cover_production_imports() -> None:
    root = Path(__file__).resolve().parent.parent
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    extras = project["optional-dependencies"]
    shared = _extra_distributions(extras, "train")
    for backend, spec in BACKEND_PRODUCTION_SPECS.items():
        installed = shared | _extra_distributions(extras, backend)
        required = {IMPORT_TO_DISTRIBUTION.get(name, name).lower() for name in spec.imports}
        assert required <= installed, (backend, sorted(required - installed))


def test_funmusic_extra_includes_immutable_snapshot_client() -> None:
    root = Path(__file__).resolve().parent.parent
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    funmusic = project["optional-dependencies"]["funmusic"]
    assert "modelscope>=1.37,<2" in funmusic


def test_nnsvs_numpy_compatibility_bound_is_backend_specific() -> None:
    root = Path(__file__).resolve().parent.parent
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    extras = project["optional-dependencies"]
    requirements = [Requirement(item) for item in extras["nnsvs"]]
    numpy = [item for item in requirements if item.name == "numpy"]
    assert len(numpy) == 1
    assert "1.24" in numpy[0].specifier and "2.3.5" in numpy[0].specifier
    assert "2.4.0" not in numpy[0].specifier and "2.4.6" not in numpy[0].specifier
    assert "numpy>=1.24" in extras["train"]
    core_numpy = [Requirement(item) for item in project["dependencies"] if _distribution(item) == "numpy"]
    assert len(core_numpy) == 1 and "2.4.0" in core_numpy[0].specifier
    assert all("numpy>=1.24,<2.4" not in items for name, items in extras.items() if name != "nnsvs")
    profile = tomllib.loads((root / "environments" / "torch-cu128-uv.toml").read_text(encoding="utf-8"))
    assert not any(_distribution(item) == "numpy" for item in profile["constraint-dependencies"])


def test_chatmusician_extra_keeps_the_native_sentencepiece_loader() -> None:
    root = Path(__file__).resolve().parent.parent
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    chatmusician = project["optional-dependencies"]["chatmusician"]
    assert "transformers>=4.57,<4.58" in chatmusician
    assert "sentencepiece>=0.2,<0.3" in chatmusician
    assert not any(item.startswith("tiktoken") for item in chatmusician)


def test_giantmusic_extra_covers_bundled_tmidix_top_level_imports() -> None:
    root = Path(__file__).resolve().parent.parent
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    giantmusic = project["optional-dependencies"]["giantmusic"]
    assert "matplotlib>=3.7,<4" in giantmusic
    assert "tqdm>=4.60,<5" in giantmusic


def test_orpheus_extra_covers_bundled_top_level_imports() -> None:
    root = Path(__file__).resolve().parent.parent
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    orpheus = project["optional-dependencies"]["orpheus"]
    assert {
        "einops>=0.8,<0.9",
        "einx>=0.2,<1",
        "matplotlib>=3.7,<4",
        "pretty-midi>=0.2.10,<0.3",
        "scikit-learn>=1.4,<2",
        "tqdm>=4.60,<5",
    } <= set(orpheus)


def test_jasco_extra_covers_audio_craft_imports_without_video_runtime() -> None:
    root = Path(__file__).resolve().parent.parent
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    jasco = set(project["optional-dependencies"]["jasco"])
    assert "decord==0.6.0" not in jasco
    assert {
        "flashy>=0.0.2",
        "dora-search>=0.1.12",
        "hydra-core>=1.3,<1.4",
        "einops>=0.8,<0.9",
        "julius",
        "librosa>=0.10,<0.12",
        "num2words",
        "soundfile>=0.12,<1",
        "spacy",
        "torchdiffeq>=0.2,<1",
        "torchmetrics>=1,<2",
        "sentencepiece>=0.2,<0.3",
    } <= jasco


def test_vidmuse_extra_covers_video_and_audio_craft_imports() -> None:
    root = Path(__file__).resolve().parent.parent
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    vidmuse = set(project["optional-dependencies"]["vidmuse"])
    assert "decord==0.6.0" not in vidmuse
    assert {
        "decord2==3.4.0",
        "torchvision>=0.22,<0.23",
        "flashy>=0.0.2",
        "dora-search>=0.1.12",
        "hydra-core>=1.3,<1.4",
        "julius",
        "librosa>=0.11,<0.12",
        "torchdiffeq>=0.2,<1",
        "torchmetrics>=1,<2",
        "num2words",
        "spacy",
        "xformers==0.0.31",
    } <= vidmuse


def test_unified_extra_pins_single_runtime_stack() -> None:
    root = Path(__file__).resolve().parent.parent
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    unified = project["optional-dependencies"]["all"]
    assert "torch==2.7.1" in unified
    assert "transformers==5.12.0" in unified
    assert "peft==0.18.1" in unified
    assert "torchao==0.9.0" in unified
    assert not any(item.startswith("deepspeed") for item in unified)


def test_unified_extra_covers_every_backend_runtime_import() -> None:
    root = Path(__file__).resolve().parent.parent
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    # `all` is installed on top of the base package, so a base dependency counts as
    # covered. Duplicating one into the extra just to satisfy this check would put the
    # same pin in two places for no benefit.
    unified = _extra_distributions(project["optional-dependencies"], "all")
    unified |= {_distribution(item) for item in project["dependencies"]}
    for backend, spec in BACKEND_PRODUCTION_SPECS.items():
        required = {IMPORT_TO_DISTRIBUTION.get(name, name).lower() for name in spec.imports}
        assert required <= unified, (backend, sorted(required - unified))


def test_root_requirements_installs_unified_extra() -> None:
    root = Path(__file__).resolve().parent.parent
    lines = [
        line.strip() for line in (root / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert lines == ["-e .[all]"]


def test_python_and_npm_versions_agree() -> None:
    root = Path(__file__).resolve().parent.parent
    pyproject_version = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    npm_version = json.loads((root / "package.json").read_text(encoding="utf-8"))["version"]
    lock = json.loads((root / "package-lock.json").read_text(encoding="utf-8"))
    import arrietty

    assert pyproject_version == npm_version == arrietty.__version__
    assert lock["version"] == lock["packages"][""]["version"] == npm_version


def test_package_exposes_a_version_string() -> None:
    import arrietty

    assert isinstance(arrietty.__version__, str)
    assert arrietty.__version__
    assert "__version__" in arrietty.__all__


def test_license_declares_vendor_scope_and_ships_vendor_license() -> None:
    root = Path(__file__).resolve().parent.parent
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert "Apache-2.0" in project["license"]
    assert "LicenseRef-Arrietty-Bundled-Third-Party" in project["license"]
    legal_files = {
        path.relative_to(root).as_posix()
        for pattern in project["license-files"]
        for path in root.glob(pattern) if path.is_file()
    }
    assert {"LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md"} <= legal_files
    assert "src/arrietty/vendors/songbloom/LICENSE" in legal_files
    assert "LICENSES/BUNDLED-THIRD-PARTY.txt" in legal_files
    assert "vendor/Jukebox/LICENSE" in legal_files
    assert "vendor/Jukebox/UPSTREAM_NOTICE.md" in legal_files
    assert "vendor/YuE2/UPSTREAM_NOTICE.md" in legal_files
    license_text = (root / "LICENSE").read_text(encoding="utf-8")
    assert license_text.startswith("                                 Apache License\n")
    assert "TERMS AND CONDITIONS" in license_text
    assert "src/arrietty/vendors/**" not in license_text
    assert "THIRD_PARTY_NOTICES.md" not in license_text
    notice_text = (root / "NOTICE").read_text(encoding="utf-8")
    assert "It does NOT cover third-party code redistributed with this project." in notice_text
    assert "src/arrietty/vendors/**" in notice_text
    assert "src/arrietty/vendors/songbloom/LICENSE" in notice_text
    assert "THIRD_PARTY_NOTICES.md" in notice_text


def test_muse_decoder_extra_matches_its_acceptance_lock() -> None:
    root = Path(__file__).resolve().parent.parent
    extra = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]["muse-decoder"]
    lock = {
        line.split("==")[0].strip().lower(): line.split("==")[1].split("+")[0].strip()
        for line in (root / "environments" / "muse-decoder.txt").read_text(encoding="utf-8").splitlines()
        if "==" in line and not line.startswith(("#", "-"))
    }
    for requirement in extra:
        if "==" not in requirement or "@" in requirement:
            continue
        name = _distribution(requirement)
        pinned = requirement.split("==")[1].split(";")[0].strip()
        if name in lock:
            assert pinned == lock[name], (name, pinned, lock[name])


def test_check_env_resolution_validates_profiles_and_detects_bad_toml(tmp_path: Path) -> None:
    from scripts import check_env_resolution

    count, errors = check_env_resolution.check_all(diff_only=False, dry_compile=False)
    assert count >= 10
    assert errors == []

    bad_profile = tmp_path / "broken-uv.toml"
    bad_profile.write_text('python = "not-a-version"\npackages = [""]\n', encoding="utf-8")
    bad_errors = check_env_resolution.validate_env_profile(bad_profile, dry_compile=False)
    assert len(bad_errors) >= 2

    bad_pyproject = tmp_path / "pyproject.toml"
    bad_pyproject.write_text('[project.optional-dependencies]\nbad = ["???invalid"]\n', encoding="utf-8")
    pyproject_errors = check_env_resolution.validate_pyproject_extras(bad_pyproject)
    assert pyproject_errors


def test_g4_hardened_backend_extras_declare_runtime_packages() -> None:
    root = Path(__file__).resolve().parent.parent
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    extras = project["optional-dependencies"]
    assert {"basic-pitch", "onnxruntime"} <= _extra_distributions(extras, "basic_pitch")
    assert {"torch", "audio-separator"} <= _extra_distributions(extras, "bs_roformer")
    assert {"torch", "clearvoice"} <= _extra_distributions(extras, "clearervoice")
    assert {"torch", "demucs"} <= _extra_distributions(extras, "demucs")
    assert {"torch", "transformers"} <= _extra_distributions(extras, "mimi")
    assert {"voxcpm", "torch"} <= _extra_distributions(extras, "voxcpm2")
    assert "torchtune==0.4.0" in extras["heartlib"]
    assert "torchao==0.9.0" in extras["heartlib"]
    assert "torch>=2.3,<3" in extras["aria"]
