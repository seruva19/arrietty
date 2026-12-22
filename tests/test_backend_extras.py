from __future__ import annotations

import ast
from pathlib import Path
import sys

from packaging.requirements import Requirement

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 compatibility
    import tomli as tomllib

from arrietty.backend_extras import FAMILY_EXTRAS, extra_for_backend
from arrietty.model_backends.registry import all_backend_ids


ROOT = Path(__file__).resolve().parent.parent


def optional_dependencies() -> dict[str, list[str]]:
    with (ROOT / "pyproject.toml").open("rb") as pyproject_file:
        return tomllib.load(pyproject_file)["project"]["optional-dependencies"]


def test_stable_audio_open_keeps_pandas_on_the_numpy_1_abi() -> None:
    requirements = {
        Requirement(value).name.lower(): Requirement(value)
        for value in optional_dependencies()["stable_audio_open"]
    }

    numpy = requirements["numpy"]
    pandas = requirements["pandas"]
    assert numpy.specifier.contains("1.26.4", prereleases=True)
    assert not numpy.specifier.contains("2.0.0", prereleases=True)
    assert pandas.specifier.contains("2.0.2", prereleases=True)
    assert not pandas.specifier.contains("2.0.3", prereleases=True)


def test_sonicmaster_extra_covers_bundled_model_imports() -> None:
    extras = optional_dependencies()
    requirements = {
        Requirement(value).name.lower().replace("_", "-")
        for name in ("train", "sonicmaster")
        for value in extras[name]
    }
    with (ROOT / "pyproject.toml").open("rb") as project_file:
        requirements.update(
            Requirement(value).name.lower().replace("_", "-")
            for value in tomllib.load(project_file)["project"]["dependencies"]
        )
    imports: set[str] = set()
    for name in ("model.py", "utils.py"):
        tree = ast.parse((ROOT / "vendor" / "SonicMaster" / name).read_bytes())
        for node in tree.body:
            if isinstance(node, ast.Import):
                imports.update(alias.name.split(".", 1)[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imports.add(node.module.split(".", 1)[0])
    external = imports - sys.stdlib_module_names - {"model", "utils"}
    distributions = {"yaml": "pyyaml"}
    assert {distributions.get(name, name).replace("_", "-") for name in external} <= requirements


def test_hq_svc_extra_includes_the_vocoder_plotting_dependency() -> None:
    requirements = {
        Requirement(value).name: Requirement(value)
        for value in optional_dependencies()["hq_svc"]
    }
    assert "matplotlib" in requirements
    assert "3.7" in requirements["matplotlib"].specifier
    assert "3.11" not in requirements["matplotlib"].specifier


def test_openmusic_extra_declares_the_configured_model_import_closure() -> None:
    requirements = {
        Requirement(value).name.lower(): Requirement(value)
        for value in optional_dependencies()["openmusic"]
    }

    assert {
        "matplotlib",
        "pandas",
        "decord2",
        "taming-transformers-rom1504",
        "wandb",
        "wget",
        "xformers",
    } <= set(requirements)

    matplotlib = requirements["matplotlib"]
    assert matplotlib.specifier.contains("3.10.8", prereleases=True)
    assert not matplotlib.specifier.contains("3.11.0", prereleases=True)

    pandas = requirements["pandas"]
    assert pandas.specifier.contains("2.0.0", prereleases=True)
    assert not pandas.specifier.contains("3.0.0", prereleases=True)

    xformers = requirements["xformers"]
    assert xformers.specifier.contains("0.0.32.post2", prereleases=True)
    assert not xformers.specifier.contains("0.0.31", prereleases=True)
    assert not xformers.specifier.contains("0.0.33", prereleases=True)

    decord2 = requirements["decord2"]
    assert decord2.specifier.contains("3.4.0", prereleases=True)
    assert not decord2.specifier.contains("3.3.0", prereleases=True)

    transformers = requirements["transformers"]
    assert transformers.specifier.contains("5.19.0", prereleases=True)
    assert not transformers.specifier.contains("6.0.0", prereleases=True)

    vendor = ROOT / "vendor" / "OpenMusic" / "audioldm_train"

    def top_level_import_roots(relative_path: str) -> set[str]:
        tree = ast.parse((vendor / relative_path).read_bytes())
        roots: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                roots.update(alias.name.split(".", 1)[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                roots.add(node.module.split(".", 1)[0])
        return roots

    # These modules are instantiated by the checked-in qa_mdt configuration.
    # Importing utilities.model_util first imports utilities.tools through the
    # package initializer; conditional_models imports clap.training.data.
    assert "matplotlib" in top_level_import_roots("utilities/tools.py")
    assert "wandb" in top_level_import_roots("modules/latent_encoder/autoencoder.py")
    assert "taming" in top_level_import_roots("losses/contperceptual.py")
    assert "xformers" in top_level_import_roots("modules/diffusionmodules/PixArt.py")
    assert "wget" in top_level_import_roots("modules/clap/training/data.py")
    assert "pandas" in top_level_import_roots("utilities/data/dataset.py")
    assert "pandas" in top_level_import_roots("modules/clap/training/data.py")
    assert "pandas" in top_level_import_roots("modules/audiomae/audiovisual_dataset.py")
    assert "decord" in top_level_import_roots("modules/audiomae/audiovisual_dataset.py")

    clap_data = ast.parse((vendor / "modules/clap/training/data.py").read_bytes())
    top_level_calls = {
        ast.unparse(call.func)
        for statement in clap_data.body
        if not isinstance(statement, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        for call in ast.walk(statement)
        if isinstance(call, ast.Call)
    }
    assert "RobertaTokenizer.from_pretrained" not in top_level_calls

    lazy_loader = next(
        node
        for node in clap_data.body
        if isinstance(node, ast.FunctionDef) and node.name == "_get_roberta_tokenizer"
    )
    lazy_calls = {
        ast.unparse(call.func)
        for call in ast.walk(lazy_loader)
        if isinstance(call, ast.Call)
    }
    assert "RobertaTokenizer.from_pretrained" in lazy_calls
    assert sum(
        isinstance(node, ast.Call)
        and ast.unparse(node.func) == "_get_roberta_tokenizer"
        for node in ast.walk(clap_data)
    ) == 4

    conditional = ast.parse((vendor / "conditional_models.py").read_bytes())
    transformers_imports = {
        alias.name
        for node in conditional.body
        if isinstance(node, ast.ImportFrom)
        and node.level == 0
        and node.module
        and node.module.startswith("transformers")
        for alias in node.names
    }
    assert {
        "AutoTokenizer",
        "GPT2Model",
        "GPT2Tokenizer",
        "MT5EncoderModel",
        "RobertaTokenizer",
        "SpeechT5EncoderWithTextPrenet",
        "SpeechT5Processor",
        "T5EncoderModel",
    } <= transformers_imports


def test_every_registered_backend_has_an_install_extra() -> None:
    backend_ids = all_backend_ids()
    extras = optional_dependencies()

    assert len(backend_ids) >= 165
    assert {
        backend: extra_for_backend(backend)
        for backend in backend_ids
        if extra_for_backend(backend) not in extras
    } == {}


def test_family_backends_use_their_shared_extra() -> None:
    assert {
        backend: extra_for_backend(backend) for backend in FAMILY_EXTRAS
    } == FAMILY_EXTRAS


def test_family_extras_include_backend_specific_dependencies() -> None:
    extras = optional_dependencies()
    missing: dict[str, list[str]] = {}
    for backend, family in FAMILY_EXTRAS.items():
        backend_requirements = {
            requirement
            for requirement in extras[backend]
            if not requirement.startswith("arrietty[")
        }
        family_requirements = set(extras[family])
        if difference := sorted(backend_requirements - family_requirements):
            missing[backend] = difference

    assert missing == {}


def test_tango2_declares_eager_vendor_imports_in_direct_and_managed_extras() -> None:
    extras = optional_dependencies()
    for extra in ("tango2", "audio_diffusion"):
        requirements = {
            Requirement(value).name.lower(): Requirement(value)
            for value in extras[extra]
        }
        pandas = requirements["pandas"]
        assert pandas.specifier.contains("2.0.0", prereleases=True)
        assert not pandas.specifier.contains("3.0.0", prereleases=True)
        tqdm = requirements["tqdm"]
        assert tqdm.specifier.contains("4.66.0", prereleases=True)
        assert not tqdm.specifier.contains("5.0.0", prereleases=True)
        scipy = requirements["scipy"]
        assert scipy.specifier.contains("1.13.0", prereleases=True)
        assert not scipy.specifier.contains("2.0.0", prereleases=True)
        librosa = requirements["librosa"]
        assert librosa.specifier.contains("0.11.0", prereleases=True)
        assert not librosa.specifier.contains("0.12.0", prereleases=True)


def test_non_family_backends_use_same_name_extra() -> None:
    assert {
        backend
        for backend in all_backend_ids() - FAMILY_EXTRAS.keys()
        if extra_for_backend(backend) != backend
    } == set()


def test_jasco_uses_its_dedicated_non_video_audio_craft_closure() -> None:
    assert extra_for_backend("jasco") == "jasco"
    requirements = set(optional_dependencies()["jasco"])
    assert "decord==0.6.0" not in requirements
    assert {
        "flashy>=0.0.2",
        "dora-search>=0.1.12",
        "hydra-core>=1.3,<1.4",
        "julius",
        "num2words",
        "spacy",
        "xformers==0.0.31",
    } <= requirements


def test_vidmuse_uses_its_dedicated_video_audio_craft_closure() -> None:
    assert extra_for_backend("vidmuse") == "vidmuse"
    requirements = set(optional_dependencies()["vidmuse"])
    assert "decord==0.6.0" not in requirements
    assert {
        "decord2==3.4.0",
        "torchvision>=0.22,<0.23",
        "flashy>=0.0.2",
        "dora-search>=0.1.12",
        "hydra-core>=1.3,<1.4",
        "julius",
        "num2words",
        "spacy",
        "xformers==0.0.31",
    } <= requirements


def test_vampnet_extra_excludes_unbuildable_legacy_transformers_resolution() -> None:
    with (ROOT / "pyproject.toml").open("rb") as pyproject_file:
        extras = tomllib.load(pyproject_file)["project"]["optional-dependencies"]
    assert "transformers>=5.8,<6" in extras["vampnet"]


def test_llambada_extra_declares_torchvision_for_the_torch_28_profile() -> None:
    requirements = {
        Requirement(value).name.lower(): Requirement(value)
        for value in optional_dependencies()["llambada"]
    }

    torchvision = requirements["torchvision"]
    assert torchvision.specifier.contains("0.23.0", prereleases=True)
    assert not torchvision.specifier.contains("0.22.1", prereleases=True)
    assert not torchvision.specifier.contains("0.24.0", prereleases=True)


def test_anyaccomp_extra_declares_runtime_import_closure() -> None:
    with (ROOT / "pyproject.toml").open("rb") as pyproject_file:
        project = tomllib.load(pyproject_file)["project"]
    extras = project["optional-dependencies"]
    requirements = set(project["dependencies"]) | set(extras["train"]) | set(extras["anyaccomp"])

    assert {
        "arrietty[train]",
        "huggingface_hub>=0.25.2",
        "torch>=2.4.0",
        "torchaudio>=2.4.0",
        "numpy>=1.24",
        "soundfile>=0.13.1",
        "safetensors>=0.7.0",
        "einops>=0.8.1",
        "librosa>=0.11,<0.12",
        "pyworld==0.3.5",
        "scipy>=1.13,<2",
        "transformers>=5.8,<6",
        "tqdm>=4.66,<5",
    }.issubset(requirements)


def test_textune_extra_pins_supported_torch_runtime_pair() -> None:
    requirements = {
        requirement.name: requirement
        for value in optional_dependencies()["textune"]
        if (requirement := Requirement(value)).name in {"torch", "torchaudio"}
    }

    assert set(requirements) == {"torch", "torchaudio"}
    for requirement in requirements.values():
        assert requirement.specifier.contains("2.8.0", prereleases=True)
        assert not requirement.specifier.contains("2.8.1", prereleases=True)
        assert not requirement.specifier.contains("2.11.0", prereleases=True)


def test_moonbeam_extra_admits_reviewed_torch_profiles_below_29() -> None:
    requirements = {
        Requirement(value).name.lower(): Requirement(value)
        for value in optional_dependencies()["moonbeam"]
    }

    torch = requirements["torch"]
    assert torch.specifier.contains("2.6.0", prereleases=True)
    assert torch.specifier.contains("2.8.0+cu128", prereleases=True)
    assert not torch.specifier.contains("2.9.0", prereleases=True)
    assert {"mido", "pretty-midi"} <= set(requirements)


def test_stable_audio3_extra_declares_native_training_imports_without_peft() -> None:
    requirements = {
        Requirement(value).name.lower()
        for value in optional_dependencies()["stable_audio3"]
    }

    # stable_audio_3.training.diffusion imports the plotting helper and logging
    # module at import time; the plotting helper imports PIL.
    assert {"matplotlib", "pillow", "wandb"}.issubset(requirements)
    assert "peft" not in requirements


def test_diffrhythm2_extra_declares_mandarin_frontend_dependency() -> None:
    requirements = {
        Requirement(value).name.lower(): Requirement(value)
        for value in optional_dependencies()["diffrhythm2"]
    }

    assert requirements["pypinyin"].specifier.contains("0.54.0", prereleases=True)
    assert not requirements["pypinyin"].specifier.contains("0.53.0", prereleases=True)


def test_audiogen_extra_includes_native_audiocraft_and_t5_tokenizer_dependencies() -> None:
    requirements = {
        Requirement(value).name.lower(): Requirement(value)
        for value in optional_dependencies()["audiogen"]
    }

    assert {"arrietty","flashy","dora-search","hydra-core","omegaconf","einops",
            "julius","librosa","num2words","soundfile","spacy","torchdiffeq",
            "torchmetrics","av","xformers","sentencepiece"} <= set(requirements)
    assert set(requirements["arrietty"].extras) == {"train"}
    # AudioGen's text/audio path never imports AudioCraft's video dataset reader.
    # The upstream decord 0.6 wheel reports the wrong platform to strict pip check.
    assert "decord" not in requirements
    sentencepiece = requirements["sentencepiece"]
    assert sentencepiece.specifier.contains("0.2.0", prereleases=True)
    assert not sentencepiece.specifier.contains("0.1.99", prereleases=True)


def test_musicgen_style_extra_includes_native_audiocraft_dependency_closure() -> None:
    requirements = {
        Requirement(value).name.lower(): Requirement(value)
        for value in optional_dependencies()["musicgen_style"]
    }

    assert {"arrietty", "flashy", "dora-search", "hydra-core", "omegaconf", "einops",
            "julius", "librosa", "num2words", "soundfile", "spacy", "torchdiffeq",
            "torchmetrics", "av", "xformers", "sentencepiece"} <= set(requirements)
    assert set(requirements["arrietty"].extras) == {"train"}
    # The active MusicGen-Style text/audio path does not import AudioCraft's video reader.
    assert "decord" not in requirements


def test_magnet_extra_includes_native_audiocraft_dependency_closure() -> None:
    requirements = {
        Requirement(value).name: Requirement(value)
        for value in optional_dependencies()["magnet"]
    }
    assert {
        "flashy", "dora-search", "hydra-core", "omegaconf", "einops", "julius",
        "librosa", "num2words", "soundfile", "spacy", "torchdiffeq",
        "torchmetrics", "av", "xformers", "sentencepiece",
    } <= set(requirements)
    assert set(requirements["arrietty"].extras) == {"train"}
    assert "decord" not in requirements


def test_audiox_extra_matches_supported_text_only_base_dependency_closure() -> None:
    requirements = {
        Requirement(value).name.lower(): Requirement(value)
        for value in optional_dependencies()["audiox"]
    }

    assert {"arrietty", "transformers", "peft", "einops", "einops-exts",
            "descript-audio-codec", "x-transformers", "vector-quantize-pytorch",
            "alias-free-torch", "k-diffusion", "torchvision", "scipy",
            "safetensors", "pyyaml"} <= set(requirements)
    assert set(requirements["arrietty"].extras) == {"train"}
    assert "decord" not in requirements


def test_funmusic_extra_declares_native_training_import_dependency() -> None:
    requirements = {
        Requirement(value).name.lower(): Requirement(value)
        for value in optional_dependencies()["funmusic"]
    }

    deepspeed = requirements["deepspeed"]
    assert deepspeed.specifier.contains("0.14.2", prereleases=True)
    assert deepspeed.specifier.contains("0.19.2", prereleases=True)
    assert not deepspeed.specifier.contains("0.20.0", prereleases=True)
    rich = requirements["rich"]
    assert rich.specifier.contains("13.7.1", prereleases=True)
    assert not rich.specifier.contains("13.7.0", prereleases=True)


def test_tria_extra_declares_pinned_source_eager_import_dependency() -> None:
    requirements = {
        Requirement(value).name.lower(): Requirement(value)
        for value in optional_dependencies()["tria"]
    }

    primepy = requirements["primepy"]
    assert primepy.specifier.contains("1.3", prereleases=True)
    assert not primepy.specifier.contains("1.1", prereleases=True)


def test_heartlib_extra_keeps_torchtune_dataset_arrow_abi() -> None:
    requirements = {
        Requirement(value).name.lower(): Requirement(value)
        for value in optional_dependencies()["heartlib"]
    }

    pyarrow = requirements["pyarrow"]
    assert pyarrow.specifier.contains("15.0.0", prereleases=True)
    assert pyarrow.specifier.contains("20.0.0", prereleases=True)
    assert not pyarrow.specifier.contains("21.0.0", prereleases=True)
    vector_quantize = requirements["vector-quantize-pytorch"]
    assert vector_quantize.specifier.contains("1.27.15", prereleases=True)
    assert not vector_quantize.specifier.contains("1.27.14", prereleases=True)


def test_muse_extra_covers_the_decode_only_mucodec_import_closure() -> None:
    with (ROOT / "pyproject.toml").open("rb") as pyproject_file:
        project = tomllib.load(pyproject_file)["project"]
    extras = project["optional-dependencies"]
    requirements = {
        Requirement(value).name.lower()
        for value in project["dependencies"] + extras["train"] + extras["muse"]
    }
    # These modules are eagerly loaded by MuCodec's generate.py. MuQ's encoder
    # is replaced by muse_decode's decode-only shim; VAE visualization is unused.
    modules = (
        "generate.py", "model.py", "models/transformer_2d_flow.py",
        "models/attention.py", "libs/rvq/descript_quantize3.py",
        "tools/torch_tools.py", "tools/get_melvaehifigan48k.py",
    )
    imports: set[str] = set()
    for module in modules:
        tree = ast.parse((ROOT / "vendor" / "MuCodec" / module).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Import):
                imports.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module.split(".")[0])
    internal = {"model", "models", "tools", "libs", "muq_dev"}
    distributions = {"yaml": "pyyaml"}
    external = imports - sys.stdlib_module_names - internal
    assert {distributions.get(name, name) for name in external} <= requirements
    assert extra_for_backend("muse") == "muse"
    # Audio decoding needs no legacy fairseq encoder or Python-3.10-only profile.
    assert "fairseq" not in requirements


def test_muse_decoder_keeps_the_supported_legacy_diffusers_api_profile() -> None:
    extras = optional_dependencies()
    requirements = {
        Requirement(value).name.lower(): Requirement(value)
        for value in extras["muse"]
    }
    assert requirements["diffusers"].specifier.contains("0.35.2")
    assert not requirements["diffusers"].specifier.contains("0.38.0")
    decoder = {
        Requirement(value).name.lower(): Requirement(value)
        for value in extras["muse-decoder"]
    }
    assert requirements["diffusers"].specifier == decoder["diffusers"].specifier
    assert requirements["transformers"].specifier.contains("4.57.6")
    assert not requirements["transformers"].specifier.contains("5.8.0")
