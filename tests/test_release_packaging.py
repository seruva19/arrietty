from __future__ import annotations

import glob
import hashlib
import io
import os
from email.parser import BytesParser
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import tarfile
import zipfile

import pytest
import setuptools


# Reconstruct the supplied pre-split LICENSE to check its complete Apache tail.
_PRE_SPLIT_LICENSE_PREFIX = """\
Arrietty licensing scope
========================

The Apache License 2.0 reproduced below covers Arrietty's own source code,
configuration, documentation, and assets, except material expressly released
under other terms, such as the CC0 examples described below.

It does NOT cover third-party code redistributed with this project. Third-party
material under `vendor/**` and `src/arrietty/vendors/**`, and the upstream test
excerpt in `tests/fixtures/ultimate_drums/`, remains under its own terms. The
original examples in `vendor/ArriettyExamples/` are dedicated under CC0-1.0;
see their `LICENSE`. Some third-party terms are more
restrictive than Apache-2.0 and are non-commercial or academic-use-only
(for example the vendored SongBloom subset, see
`src/arrietty/vendors/songbloom/LICENSE`).

See THIRD_PARTY_NOTICES.md for the per-component list of upstream projects,
their licenses, and the restrictions that apply to them.

----------------------------------------------------------------------

Copyright 2026 seruva19

"""


def test_release_root_license_and_notice():
    root = Path(__file__).resolve().parents[1]
    license_bytes = (root / "LICENSE").read_bytes()
    assert license_bytes.startswith(b"                                 Apache License\n")
    assert b"Arrietty" not in license_bytes
    assert hashlib.sha256(_PRE_SPLIT_LICENSE_PREFIX.encode("utf-8") + license_bytes).hexdigest() == (
        "dd96184c741f5d5b2791f9e30d1131c0ed33e821438625ad8a0e180cec60401f"
    )
    expected_notice = _PRE_SPLIT_LICENSE_PREFIX.replace(
        "The Apache License 2.0 reproduced below covers",
        "The Apache License 2.0 reproduced in `LICENSE` covers",
        1,
    ).removesuffix("\n")
    assert (root / "NOTICE").read_bytes() == expected_notice.encode("utf-8")


def test_project_license_files_preserve_patterns_and_include_notice():
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib

    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["license"] == "Apache-2.0 AND LicenseRef-Arrietty-Bundled-Third-Party"
    assert {
        "LICENSE",
        "NOTICE",
        "LICENSES/*",
        "THIRD_PARTY_NOTICES.md",
        "vendor/**/[Ll][Ii][Cc][Ee][Nn][Ss][Ee]*",
        "vendor/**/[Ll][Ii][Cc][Ee][Nn][Ss][Ee][Ss]/*",
        "vendor/**/[Nn][Oo][Tt][Ii][Cc][Ee]*",
        "vendor/**/UPSTREAM_NOTICE.md",
        "src/arrietty/vendors/**/[Ll][Ii][Cc][Ee][Nn][Ss][Ee]*",
        "src/arrietty/vendors/**/UPSTREAM_NOTICE.md",
    } <= set(project["license-files"])


@pytest.mark.skipif(
    os.environ.get("ARRIETTY_TEST_BUILT_DISTS") != "1",
    reason="run against built artifacts in the packaging job",
)
def test_release_distributions_include_licenses_and_notices():
    root = Path(__file__).resolve().parents[1]
    expected = {name: (root / name).read_bytes() for name in ("LICENSE", "NOTICE")}

    def one(pattern):
        matches = list(root.glob(pattern))
        assert len(matches) == 1, f"{pattern}: {matches}"
        return matches[0]

    def check_license_headers(data):
        metadata = BytesParser().parsebytes(data, headersonly=True)
        entries = metadata.get_all("License-File", [])
        for name in expected:
            assert entries.count(name) == 1, (name, entries)

    for wheel in (one("dist/*.whl"), one("rebuilt-dist/*.whl")):
        parts = wheel.name.removesuffix(".whl").split("-")
        assert len(parts) >= 5, wheel
        info_dir = f"{parts[0]}-{parts[1]}.dist-info"
        with zipfile.ZipFile(wheel) as archive:
            names = archive.namelist()
            metadata_name = f"{info_dir}/METADATA"
            assert [
                name for name in names
                if name.count("/") == 1 and name.endswith(".dist-info/METADATA")
            ] == [metadata_name]
            check_license_headers(archive.read(metadata_name))
            for name, content in expected.items():
                member = f"{info_dir}/licenses/{name}"
                assert names.count(member) == 1, (wheel, member)
                assert archive.read(member) == content, (wheel, member)

    sdist = one("dist/*.tar.gz")
    prefix = sdist.name.removesuffix(".tar.gz")
    with tarfile.open(sdist, "r:gz") as archive:
        members = archive.getmembers()

        def read_member(name):
            full_name = f"{prefix}/{name}"
            matches = [member for member in members if member.name == full_name]
            assert len(matches) == 1 and matches[0].isfile(), full_name
            stream = archive.extractfile(matches[0])
            assert stream is not None, full_name
            return stream.read()

        check_license_headers(read_member("PKG-INFO"))
        for name, content in expected.items():
            assert read_member(name) == content, (sdist, name)


@pytest.mark.parametrize("autocrlf", ["false", "true", "input"])
def test_git_checkout_preserves_release_bytes(tmp_path, autocrlf):
    git = shutil.which("git")
    if git is None:
        pytest.skip("Git is required to check the release byte contract")
    root = Path(__file__).resolve().parents[1]
    source, checkout = tmp_path / "source", tmp_path / "checkout"
    source.mkdir()
    checkout.mkdir()
    # Reviewed sources can have CRLF or mixed endings; scripts are authored LF.
    payloads = {
        ".gitattributes": (root / ".gitattributes").read_bytes(),
        "src/arrietty/example.py": b"first = 1\r\nsecond = 2\n",
        "vendor/Example/SOURCE_MANIFEST.json": b'{"files": []}\r\n',
        "vendor/Example/LICENSE": b"License\r\n",
        "scripts/example.sh": b"#!/bin/sh\nprintf 'ok\\n'\n",
        "scripts/example.ps1": b"Write-Output 'ok'\n",
        "scripts/example.cmd": b"@echo ok\r\n",
        "fixture.wav": b"RIFF\x00\r\n\xff\n",
    }
    for name, data in payloads.items():
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    empty = tmp_path / "empty-config"
    empty.write_bytes(b"")
    template = tmp_path / "empty-template"
    template.mkdir()
    env = os.environ.copy()
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=str(empty))
    command = [git, "-C", str(source), "-c", f"core.autocrlf={autocrlf}",
               "-c", f"core.attributesFile={empty}", "-c", f"core.excludesFile={empty}"]
    for args in (["init", f"--template={template}"], ["add", "--all"],
                 ["checkout-index", "--all", f"--prefix={checkout.as_posix()}/"]):
        subprocess.run(command + args, env=env, check=True, capture_output=True)
    assert {p.relative_to(checkout).as_posix(): p.read_bytes()
            for p in checkout.rglob("*") if p.is_file()} == payloads


def test_shipped_shell_scripts_are_authored_with_posix_line_endings():
    from scripts.export_release import collect_release_files

    root = Path(__file__).resolve().parents[1]
    candidates = [path.relative_to(root).as_posix()
                  for directory in ("scripts", "vendor")
                  for path in (root / directory).rglob("*.sh")]
    shipped = collect_release_files(root, candidates)
    assert shipped
    for name, path in shipped:
        payload = path.read_bytes()
        assert b"\r" not in payload, name
        assert not payload.startswith((b"\xef\xbb\xbf", b"\xff\xfe", b"\xfe\xff")), name


def test_project_license_file_globs_cover_rule_guided_component_licenses():
    try:
        import tomllib
    except ModuleNotFoundError:
        tomllib = pytest.importorskip("tomli")
    root = Path(__file__).resolve().parents[1]
    patterns = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "license-files"
    ]
    covered = {
        path.relative_to(root).as_posix()
        for pattern in patterns
        for match in glob.glob(str(root / pattern), recursive=True)
        if (path := Path(match)).is_file()
    }
    expected = {
        "vendor/rule-guided-music/LICENSES/CompVis-latent-diffusion-MIT.txt",
        "vendor/rule-guided-music/LICENSES/CompVis-taming-transformers-MIT.txt",
        "vendor/rule-guided-music/LICENSES/facebookresearch-DiT-CC-BY-NC-4.0.txt",
        "vendor/rule-guided-music/LICENSES/openai-baselines-MIT.txt",
        "vendor/rule-guided-music/LICENSES/openai-guided-diffusion-MIT.txt",
    }
    assert {
        path.relative_to(root).as_posix()
        for path in (root / "vendor" / "rule-guided-music" / "LICENSES").glob("*")
        if path.is_file()
    } == expected
    assert expected <= covered


def test_project_license_file_globs_preserve_upstream_filename_case():
    try:
        import tomllib
    except ModuleNotFoundError:
        tomllib = pytest.importorskip("tomli")
    root = Path(__file__).resolve().parents[1]
    patterns = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "license-files"
    ]
    expected = {
        "vendor/ComposersAssistant/license.txt",
        "vendor/ComposersAssistant/v1/license.txt",
        "vendor/TangoFlux/Notice",
        "vendor/YuE2/licenses/SnakeBeta-NVIDIA-MIT.txt",
        "vendor/YuE2/licenses/stable-audio-tools-MIT.txt",
    }
    assert all((root / name).is_file() for name in expected)
    # Preserve spelling as returned by the configured globs: resolving paths here
    # would hide Windows aliases such as LICENSES for the actual licenses directory.
    covered = {
        path.relative_to(root).as_posix()
        for pattern in patterns
        for match in glob.glob(str(root / pattern), recursive=True)
        if (path := Path(match)).is_file()
    }
    assert expected <= covered


def test_wheel_data_files_cover_every_shipped_config_and_workflow():
    try:
        import tomllib
    except ModuleNotFoundError:
        tomllib = pytest.importorskip("tomli")
    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    entries = project["tool"]["setuptools"]["data-files"]
    config_files = {path.relative_to(root).as_posix() for path in (root / "configs").glob("*/*") if path.is_file()}
    config_files.update(
        path.relative_to(root).as_posix()
        for path in (root / "configs").rglob("*")
        if path.is_file() and path.suffix.lower() in {".json", ".yaml"}
    )
    packaged = set()
    for destination, patterns in entries.items():
        if not destination.startswith("share/arrietty/configs/"):
            continue
        for pattern in patterns:
            for match in glob.glob(str(root / pattern)):
                path = Path(match)
                if not path.is_file():
                    continue
                relative = path.relative_to(root).as_posix()
                assert destination.endswith("/" + path.parent.name), relative
                packaged.add(relative)
    assert config_files == packaged
    assert {
        "configs/notochord/checkpoints/notochord/lakh/model_config.json",
        "configs/notochord/checkpoints/notochord/lakh/PROVENANCE.json",
    } <= packaged
    assert "configs/musicgen/workflow-training-stereo-small.json" in packaged
    assert "configs/ultimate_drums/workflow-inference.json" in packaged


def test_built_web_assets_match_the_installed_data_file_mapping():
    try:
        import tomllib
    except ModuleNotFoundError:
        tomllib = pytest.importorskip("tomli")
    root = Path(__file__).resolve().parents[1]
    entries = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))[
        "tool"
    ]["setuptools"]["data-files"]["share/arrietty/web/assets"]
    packaged = {
        path.relative_to(root).as_posix()
        for pattern in entries
        for match in glob.glob(str(root / pattern))
        if (path := Path(match)).is_file()
    }
    built = {
        path.relative_to(root).as_posix()
        for path in (root / "web" / "assets").rglob("*")
        if path.is_file()
    }
    assert built == packaged
    assert {".woff", ".woff2"} <= {Path(name).suffix.lower() for name in packaged}
    png_names = {Path(name).name for name in packaged if Path(name).suffix.lower() == ".png"}
    assert any(name.startswith("arrietty-mark-dark-") for name in png_names)
    assert any(name.startswith("arrietty-mark-light-") for name in png_names)


def test_brand_mark_sources_survive_source_packaging(monkeypatch):
    from setuptools.command.egg_info import FileList

    root = Path(__file__).resolve().parents[1]
    expected = {
        "frontend/src/assets/arrietty-mark-dark.png",
        "frontend/src/assets/arrietty-mark-light.png",
    }
    assert all((root / name).is_file() for name in expected)
    monkeypatch.chdir(root)
    manifest = FileList()
    manifest.set_allfiles([str(Path(name)) for name in sorted(expected)])
    for line in (root / "MANIFEST.in").read_text(encoding="utf-8").splitlines():
        manifest.process_template_line(line)
    assert expected <= {Path(name).as_posix() for name in manifest.files}


def test_anticipatory_extra_uses_the_reviewed_source_pin_not_missing_pypi_release():
    try:
        import tomllib
    except ModuleNotFoundError:
        tomllib = pytest.importorskip("tomli")
    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    requirements = project["optional-dependencies"]["anticipatory"]
    anticipation = [item for item in requirements if item.startswith("anticipation")]
    assert anticipation == [
        "anticipation @ git+https://github.com/jthickstun/anticipation.git"
        "@af37397922665a0fb8d474d7988b0f3755a38d45"
    ]


def test_stable_audio_core_excludes_blocked_optional_clap_metrics_dependency():
    try:
        import tomllib
    except ModuleNotFoundError:
        tomllib = pytest.importorskip("tomli")
    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    extras = project["optional-dependencies"]
    assert extras["stable_audio_clap_metrics"] == ["laion-clap==1.1.4"]
    assert not any("laion-clap" in item for item in extras["all"])

    vendor_project = tomllib.loads(
        (root / "vendor" / "stable-audio-tools" / "pyproject.toml").read_text(encoding="utf-8")
    )["project"]
    vendor = vendor_project["optional-dependencies"]
    assert vendor["metrics-clap"] == ["laion-clap==1.1.4"]
    assert not any("laion-clap" in item for item in vendor["train"])
    assert vendor["all"] == ["stable-audio-tools[train,ui]"]
    expected_core = {
        "arrietty[train]", "k-diffusion", *vendor_project["dependencies"], *vendor["train"],
        # pandas 2.0.2 in the reviewed runtime requires the NumPy 1.x ABI.
        "numpy>=1.24,<2",
    }
    assert set(extras["stable_audio_open"]) == expected_core
    assert not any(
        item.startswith(("stable-audio-tools", "flash-attn", "laion-clap"))
        for item in extras["stable_audio_open"]
    )
    assert "transformers==4.57.6" in extras["stable_audio_open"]

    metrics = (root / "vendor" / "stable-audio-tools" / "stable_audio_tools" /
               "training" / "metrics" / "fad_metrics.py").read_text(encoding="utf-8")
    assert "disable CLAP metrics until that upstream packaging blocker is resolved" in metrics


@pytest.mark.parametrize(
    ("backend", "canonical_directory"),
    [("gansynth", "GANSynth"), ("seedvc", "SeedVC")],
)
def test_doc_generator_preserves_canonical_vendor_directory_case(
    tmp_path, backend, canonical_directory
):
    from arrietty.vendor_assets import BUNDLED_VENDOR_DIRS

    assert BUNDLED_VENDOR_DIRS[backend] == canonical_directory
    root = tmp_path / "release"
    (root / "vendor" / canonical_directory).mkdir(parents=True)
    assert not (root / "configs").exists()
    symbols = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "generate_backend_docs.py"))
    symbols["main"].__globals__["ROOT"] = root
    symbols["main"](root, backend=backend)
    page = (root / "docs" / "backends" / backend / "README.md").read_text(encoding="utf-8")
    assert f"vendor/{canonical_directory}" in page


def test_bundled_vendor_registry_covers_configured_release_sources():
    from arrietty.vendor_assets import BUNDLED_VENDOR_DIRS

    root = Path(__file__).resolve().parents[1]
    missing = []
    for config in sorted((root / "configs").glob("*/example.yaml")):
        text = config.read_text(encoding="utf-8")
        backend_match = re.search(r"(?m)^  backend:\s*([^#\s]+)", text)
        vendor_match = re.search(
            r"(?m)^  (?:vendor_repo|mucodec_repo):\s*([^#\s]+)", text
        )
        if not backend_match or not vendor_match or vendor_match.group(1) == "null":
            continue
        backend = backend_match.group(1).strip("'\"")
        directory = Path(vendor_match.group(1).strip("'\"")).name
        if backend == "shao":
            assert directory == "Shao"
            assert backend not in BUNDLED_VENDOR_DIRS
            continue
        if (root / "vendor" / directory).is_dir() and BUNDLED_VENDOR_DIRS.get(backend) != directory:
            missing.append((backend, directory))
    assert not missing


def test_backend_extras_use_the_expected_torch_lines():
    try:
        import tomllib
    except ModuleNotFoundError:
        tomllib = pytest.importorskip("tomli")
    root = Path(__file__).resolve().parents[1]
    extras = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    for backend in ("acestep", "songgeneration", "musicgen", "stable_audio_open"):
        assert "torch==2.7.1" in extras[backend]
        assert "torchaudio==2.7.1" in extras[backend]
    assert "torch>=2.8,<2.9" in extras["magenta_rnn"]
    assert "torchaudio>=2.8,<2.9" in extras["magenta_rnn"]
    assert "vector-quantize-pytorch==1.29.1" in extras["acestep"]
    assert not any(item.startswith("torchao") for item in extras["acestep"])
    assert "torchtune==0.6.1" in extras["acestep"]
    assert "torchao==0.17.0" in extras["songgeneration"]


def test_sdist_manifest_prunes_frontend_dependency_caches():
    root = Path(__file__).resolve().parents[1]
    manifest = (root / "MANIFEST.in").read_text(encoding="utf-8").splitlines()
    assert "prune frontend/node_modules" in manifest
    assert "include datasets/audiox-example-manifest.csv" in manifest
    assert "include datasets/audiox-example.wav" in manifest
    assert "include datasets/LICENSE" in manifest
    assert "include datasets/folkrnn/cc0-example-v1.txt" in manifest
    assert "include vendor/YuE/inference/xcodec_mini_infer/final_ckpt/config.yaml" in manifest
    assert "include vendor/YuE/inference/xcodec_mini_infer/semantic_ckpts/hf_1_325000/config.json" in manifest
    assert "include vendor/YuE/inference/xcodec_mini_infer/semantic_ckpts/hf_1_325000/preprocessor_config.json" in manifest
    assert "recursive-include docs/backends README.md" in manifest
    assert "prune .dev" in manifest
    ignored = (root / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "!/datasets/audiox-example-manifest.csv" in ignored
    assert "!/datasets/audiox-example.wav" in ignored
    assert "!/datasets/LICENSE" in ignored
    assert "!/datasets/folkrnn/cc0-example-v1.txt" in ignored
    assert "!vendor/YuE/inference/xcodec_mini_infer/final_ckpt/config.yaml" in ignored
    assert "!vendor/YuE/inference/xcodec_mini_infer/semantic_ckpts/hf_1_325000/config.json" in ignored
    assert "!vendor/YuE/inference/xcodec_mini_infer/semantic_ckpts/hf_1_325000/preprocessor_config.json" in ignored
    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    assert ('"share/arrietty/datasets" = ["datasets/audiox-example-manifest.csv", '
            '"datasets/audiox-example.wav", "datasets/LICENSE"]') in pyproject
    source_manifest = root / "datasets/audiox-example-manifest.csv"
    audio_value = source_manifest.read_text(encoding="utf-8").splitlines()[1].split(",", 1)[0]
    installed_manifest = Path("share/arrietty/datasets/audiox-example-manifest.csv")
    assert installed_manifest.parent / audio_value == Path(
        "share/arrietty/datasets/audiox-example.wav"
    )


def test_ultimate_drums_fixture_and_license_survive_source_packaging(monkeypatch):
    from setuptools.command.egg_info import FileList

    from scripts.export_release import collect_release_files

    root = Path(__file__).resolve().parents[1]
    expected = {
        "tests/fixtures/ultimate_drums/LICENSE",
        "tests/fixtures/ultimate_drums/README.md",
        "tests/fixtures/ultimate_drums/provenance.json",
        "tests/fixtures/ultimate_drums/tmidix_midi_processor.py.txt",
    }
    assert all((root / name).is_file() for name in expected)
    monkeypatch.chdir(root)
    manifest = FileList()
    manifest.set_allfiles([str(Path(name)) for name in sorted(expected)])
    for line in (root / "MANIFEST.in").read_text(encoding="utf-8").splitlines():
        manifest.process_template_line(line)
    assert expected <= {Path(name).as_posix() for name in manifest.files}
    assert {name for name, _ in collect_release_files(root, sorted(expected))} == expected


def test_cpu_test_extra_covers_exercised_vendor_imports():
    try:
        import tomllib
    except ModuleNotFoundError:
        tomllib = pytest.importorskip("tomli")
    root = Path(__file__).resolve().parents[1]
    dependencies = set(
        tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        ["optional-dependencies"]["test"]
    )
    assert {
        "Unidecode>=1.3,<2",
        "matplotlib>=3.7,<3.11",
        "pandas>=2,<3",
        "pytorch-lightning>=2.2,<2.7",
        "torchsde>=0.2,<1",
    } <= dependencies


def _setup_symbols(monkeypatch) -> dict[str, object]:
    captured = {}
    monkeypatch.setattr(setuptools, "setup", lambda **kwargs: captured.update(kwargs))
    symbols = runpy.run_path(str(Path(__file__).resolve().parents[1] / "setup.py"))
    assert "sdist" in captured["cmdclass"]
    return symbols


def test_sdist_normalizer_removes_numeric_text_and_pax_ownership(tmp_path, monkeypatch):
    normalize = _setup_symbols(monkeypatch)["_normalize_tar_ownership"]
    archive = tmp_path / "package.tar.gz"
    payload = b"release source\n"
    with tarfile.open(archive, "w:gz", format=tarfile.PAX_FORMAT) as output:
        member = tarfile.TarInfo("package/README.md")
        member.size = len(payload)
        member.uid, member.gid = 1001, 1002
        member.uname, member.gname = "build-user", "build-group"
        member.pax_headers = {"uname": "build-user", "gname": "build-group"}
        output.addfile(member, io.BytesIO(payload))

    normalize(archive)

    with tarfile.open(archive, "r:gz") as result:
        members = result.getmembers()
        assert result.extractfile(members[0]).read() == payload
    assert members
    assert all(member.uid == 0 and member.gid == 0 for member in members)
    assert all(member.uname == "" and member.gname == "" for member in members)
    assert all(not ({"uid", "gid", "uname", "gname"} & set(member.pax_headers)) for member in members)


def test_vendor_copy_bundles_source_and_excludes_runtime_artifacts(tmp_path, monkeypatch):
    symbols = _setup_symbols(monkeypatch)
    backend = tmp_path / "source" / "vendor" / "Backend"
    backend.mkdir(parents=True)
    (backend / "model.py").write_text("class Model: pass\n", encoding="utf-8")
    (backend / "weights.safetensors").write_bytes(b"local model")
    (backend / "weights.bin").write_bytes(b"local model")
    (backend / ".env").write_text("TOKEN=private", encoding="utf-8")
    (backend / "credentials.json").write_text("{}", encoding="utf-8")
    disabled_git = backend / ".git_disabled" / "objects" / "pack"
    disabled_git.mkdir(parents=True)
    (disabled_git / "local.pack").write_bytes(b"repository history")
    cache = backend / "__pycache__"
    cache.mkdir()
    (cache / "model.pyc").write_bytes(b"cache")
    modules = backend / "node_modules" / "package"
    modules.mkdir(parents=True)
    (modules / "index.js").write_text("", encoding="utf-8")

    destination = tmp_path / "wheel" / "arrietty" / "_vendor"
    stale = destination / "Backend" / "removed.py"
    stale.parent.mkdir(parents=True)
    stale.write_text("old", encoding="utf-8")
    outside = destination.parent / "keep.txt"
    outside.write_text("keep", encoding="utf-8")
    symbols["_copy_vendor_tree"](tmp_path / "source", destination)

    assert (destination / "Backend" / "model.py").is_file()
    assert not (destination / "Backend" / "weights.safetensors").exists()
    assert not (destination / "Backend" / "weights.bin").exists()
    assert not (destination / "Backend" / ".env").exists()
    assert not (destination / "Backend" / "credentials.json").exists()
    assert not (destination / "Backend" / ".git_disabled").exists()
    assert not (destination / "Backend" / "__pycache__").exists()
    assert not (destination / "Backend" / "node_modules").exists()
    assert not stale.exists()
    assert outside.read_text(encoding="utf-8") == "keep"


def test_yue_metadata_is_exact_in_vendor_inventory_and_installed_layout(tmp_path, monkeypatch):
    symbols = _setup_symbols(monkeypatch)
    checkout = Path(__file__).resolve().parents[1]
    root = tmp_path / "source"
    expected = {
        "vendor/YuE/inference/xcodec_mini_infer/final_ckpt/config.yaml",
        "vendor/YuE/inference/xcodec_mini_infer/semantic_ckpts/hf_1_325000/config.json",
        "vendor/YuE/inference/xcodec_mini_infer/semantic_ckpts/hf_1_325000/preprocessor_config.json",
    }
    for relative in expected:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((checkout / relative).read_bytes())
    for relative in (
        "vendor/YuE/inference/xcodec_mini_infer/final_ckpt/ckpt_00360000.pth",
        "vendor/YuE/inference/xcodec_mini_infer/final_ckpt/neighbor.yaml",
        "vendor/YuE/inference/xcodec_mini_infer/semantic_ckpts/hf_1_325000/model.safetensors",
        "vendor/YuE/inference/xcodec_mini_infer/semantic_ckpts/hf_1_325000/neighbor.json",
    ):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"external")

    assert {path.as_posix() for path in symbols["_vendor_files"](root)} == expected
    installed = tmp_path / "wheel/arrietty/_vendor"
    symbols["_copy_vendor_tree"](root, installed)
    for relative in expected:
        packaged = installed / Path(relative).relative_to("vendor")
        assert packaged.read_bytes() == (checkout / relative).read_bytes()
    assert not any(path.name in {"ckpt_00360000.pth", "model.safetensors", "neighbor.yaml", "neighbor.json"} for path in installed.rglob("*"))

    strict = tmp_path / "strict-source"
    (strict / "src/arrietty").mkdir(parents=True)
    (strict / "setup.py").write_text("# production source marker\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Required pinned vendor config is missing"):
        symbols["_vendor_files"](strict)


def test_yue_runtime_config_contains_only_the_exact_generator_contract():
    import yaml

    root = Path(__file__).resolve().parents[1]
    path = root / "vendor/YuE/inference/xcodec_mini_infer/final_ckpt/config.yaml"
    text = path.read_text(encoding="utf-8")
    assert yaml.safe_load(text) == {
        "generator": {
            "name": "SoundStream",
            "config": {
                "n_filters": 32,
                "D": 256,
                "target_bandwidths": [0.5, 1, 1.5, 2, 4, 6],
                "ratios": [8, 5, 4, 2],
                "sample_rate": 16000,
                "bins": 1024,
            },
        },
    }
    assert not any(token in text for token in (
        "/aifs", "training_file", "validation_file", "optimizer", "criterion",
        "discriminator", "checkpoint_interval", "log_dir", "model_ckpt_dir",
    ))


def test_rule_guided_release_uses_the_explicit_runtime_subset(tmp_path, monkeypatch):
    symbols = _setup_symbols(monkeypatch)
    vendor = tmp_path / "vendor" / "rule-guided-music"
    runtime = vendor / "guided_diffusion" / "dit.py"
    runtime.parent.mkdir(parents=True)
    runtime.write_text("runtime", encoding="utf-8")
    notice = vendor / "UPSTREAM_NOTICE.md"
    notice.write_text("notice", encoding="utf-8")
    licenses = {
        "CompVis-latent-diffusion-MIT.txt",
        "CompVis-taming-transformers-MIT.txt",
        "facebookresearch-DiT-CC-BY-NC-4.0.txt",
        "openai-baselines-MIT.txt",
        "openai-guided-diffusion-MIT.txt",
    }
    for name in licenses:
        license_file = vendor / "LICENSES" / name
        license_file.parent.mkdir(parents=True, exist_ok=True)
        license_file.write_text("license", encoding="utf-8")
    research = vendor / "datasets" / "all_midi.csv"
    research.parent.mkdir(parents=True)
    research.write_text("private dataset index", encoding="utf-8")
    cache = vendor / "guided_diffusion" / "__pycache__" / "dit.pyc"
    cache.parent.mkdir(parents=True)
    cache.write_bytes(b"cache")

    selected = {path.as_posix() for path in symbols["_vendor_files"](tmp_path)}

    assert "vendor/rule-guided-music/guided_diffusion/dit.py" in selected
    assert "vendor/rule-guided-music/UPSTREAM_NOTICE.md" in selected
    assert {
        f"vendor/rule-guided-music/LICENSES/{name}" for name in licenses
    }.issubset(selected)
    assert "vendor/rule-guided-music/datasets/all_midi.csv" not in selected
    assert not any("__pycache__" in path or path.endswith(".pyc") for path in selected)


def test_only_pinned_recording_can_enter_release_media(tmp_path, monkeypatch):
    symbols = _setup_symbols(monkeypatch)
    root = Path(__file__).resolve().parents[1]
    selected = {path.as_posix() for path in symbols["_vendor_files"](root)}
    assert "vendor/MIDIDDSP/midi_example/ode_to_joy.mid" in selected
    assert "vendor/ArriettyExamples/synthetic_phrase.mid" in selected
    assert "vendor/ArriettyExamples/synthetic_phrase.wav" in selected
    assert "vendor/NSynth/example/bass_synthetic_033-022-050.wav" in selected

    source = tmp_path / "source" / "vendor" / "ArriettyExamples"
    source.mkdir(parents=True)
    (source / "synthetic_phrase.wav").write_bytes(b"changed audio")
    with pytest.raises(RuntimeError, match="Pinned release media changed"):
        symbols["_vendor_files"](tmp_path / "source")

    score = tmp_path / "score" / "vendor" / "ArriettyExamples"
    score.mkdir(parents=True)
    (score / "synthetic_phrase.mid").write_bytes(b"changed score")
    with pytest.raises(RuntimeError, match="Pinned release media changed"):
        symbols["_vendor_files"](tmp_path / "score")

    ode = tmp_path / "ode" / "vendor" / "MIDIDDSP" / "midi_example"
    ode.mkdir(parents=True)
    (ode / "ode_to_joy.mid").write_bytes(b"changed score")
    with pytest.raises(RuntimeError, match="Pinned release media changed"):
        symbols["_vendor_files"](tmp_path / "ode")

    note = tmp_path / "note" / "vendor" / "NSynth" / "example"
    note.mkdir(parents=True)
    (note / "bass_synthetic_033-022-050.wav").write_bytes(b"changed note")
    with pytest.raises(RuntimeError, match="Pinned release media changed"):
        symbols["_vendor_files"](tmp_path / "note")


def test_vendor_inventory_enters_nested_git_checkout_without_copying_git_state(tmp_path, monkeypatch):
    symbols = _setup_symbols(monkeypatch)
    source = tmp_path / "source"
    checkout = source / "vendor" / "Nested"
    checkout.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    subprocess.run(["git", "init", "-q", str(checkout)], check=True)
    (checkout / "model.py").write_text("class Model: pass\n", encoding="utf-8")
    (checkout / "weights.safetensors").write_bytes(b"local model")
    (checkout / "sample.wav").write_bytes(b"local sample")
    (checkout / "preprocessor.pb").write_bytes(b"local model")
    (checkout / ".env").write_text("TOKEN=private", encoding="utf-8")

    files = {path.as_posix() for path in symbols["_vendor_files"](source)}

    assert "vendor/Nested/model.py" in files
    assert not any(
        "/.git/" in f or f.endswith((".safetensors", ".wav", ".pb", "/.env"))
        for f in files
    )


def test_release_vendor_inventory_contains_every_registered_runtime_contract(monkeypatch):
    from arrietty.vendor_assets import BUNDLED_VENDOR_DIRS
    from arrietty.vendor_contracts import VENDOR_CONTRACTS

    root = Path(__file__).resolve().parents[1]
    files = {path.as_posix() for path in _setup_symbols(monkeypatch)["_vendor_files"](root)}
    missing = []
    for backend, directory in sorted(BUNDLED_VENDOR_DIRS.items()):
        contract = VENDOR_CONTRACTS.get(backend)
        if contract is None or not contract.required:
            continue
        for relative in contract.required_files:
            expected = (Path("vendor") / directory / relative).as_posix()
            if expected not in files:
                missing.append((backend, expected))
    assert not missing


@pytest.mark.parametrize("manual_root", ["Shao", "HQSVC", "SongEcho", "YingMusicSingerV1", "Tango"])
def test_package_vendor_inventory_excludes_user_provisioned_source(
    monkeypatch, tmp_path, manual_root
):
    manual = tmp_path / "vendor" / manual_root
    licensed = tmp_path / "vendor" / "Licensed"
    manual.mkdir(parents=True)
    licensed.mkdir(parents=True)
    (manual / "runtime.py").write_text("class Runtime: pass\n", encoding="utf-8")
    (licensed / "LICENSE").write_text("permissive license\n", encoding="utf-8")

    files = {path.as_posix() for path in _setup_symbols(monkeypatch)["_vendor_files"](tmp_path)}

    prefix = f"vendor/{manual_root}"
    assert not any(path == prefix or path.startswith(prefix + "/") for path in files)
    assert "vendor/Licensed/LICENSE" in files


def test_missing_checkout_uses_bundled_vendor_before_contract_validation(monkeypatch, tmp_path):
    import arrietty.vendor_assets as assets
    from arrietty.training.runtime_prepare import validate_vendor_repo

    bundled = tmp_path / "arrietty" / "_vendor" / "OpenMusic"
    required = bundled / "audioldm_train" / "__init__.py"
    required.parent.mkdir(parents=True)
    required.write_text("", encoding="utf-8")
    monkeypatch.setattr(assets, "bundled_vendor_source", lambda backend: bundled)
    trainer = type("Trainer", (), {"backend": "openmusic", "vendor_repo": tmp_path / "missing"})()
    config = type("Config", (), {"trainer": trainer})()

    validate_vendor_repo(config)

    assert config.trainer.vendor_repo == bundled


def test_vendor_inventory_rejects_symlink_ancestors(tmp_path, monkeypatch):
    symbols = _setup_symbols(monkeypatch)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "module.py").write_text("", encoding="utf-8")
    vendor = tmp_path / "source" / "vendor"
    vendor.mkdir(parents=True)
    try:
        (vendor / "linked").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("directory symlinks are unavailable")

    assert symbols["_vendor_files"](tmp_path / "source") == []


def test_example_media_excludes_upstream_and_unknown_files_at_all_boundaries(tmp_path, monkeypatch):
    import shutil
    from setuptools.dist import Distribution
    from setuptools.command.sdist import sdist

    symbols = _setup_symbols(monkeypatch)
    checkout = Path(__file__).resolve().parents[1]
    root = tmp_path / "source"
    own = root / "vendor" / "ArriettyExamples"
    own.mkdir(parents=True)
    for name in ("synthetic_phrase.wav", "synthetic_phrase.mid", "synthetic_phrase.txt", "LICENSE"):
        shutil.copy2(checkout / "vendor" / "ArriettyExamples" / name, own / name)
    extras = ["vendor/MLPSinger/example/wav/little_star.wav",
              "vendor/MLPSinger/example/mid/little_star.mid",
              "vendor/MLPSinger/example/txt/little_star.txt",
              "vendor/ArriettyExamples/unreviewed.txt"]
    for name in extras:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"unreviewed")
    expected = {"vendor/ArriettyExamples/" + name for name in
                ("synthetic_phrase.wav", "synthetic_phrase.mid", "synthetic_phrase.txt", "LICENSE")}
    assert {p.as_posix() for p in symbols["_vendor_files"](root)} == expected
    destination = tmp_path / "build" / "arrietty" / "_vendor"
    stale = destination / "MLPSinger" / "example" / "txt" / "little_star.txt"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old build")
    symbols["_copy_vendor_tree"](root, destination)
    assert not stale.exists()
    assert {"vendor/" + p.relative_to(destination).as_posix() for p in destination.rglob("*") if p.is_file()} == expected

    captured = []
    monkeypatch.setattr(sdist, "make_release_tree", lambda self, base, files: captured.extend(files))
    command = symbols["NeutralSdist"](Distribution())
    command.make_release_tree(str(tmp_path / "sdist"), extras)
    assert not set(extras) & set(captured)  # stale egg_info must not bypass vendor inventory

    export = runpy.run_path(str(checkout / "scripts" / "export_release.py"))
    selected = export["collect_release_files"](root, sorted(expected | set(extras)))
    assert {name for name, _ in selected} == expected
    for name in expected:
        original = (root / name).read_bytes()
        (root / name).write_bytes(original + b"changed")
        with pytest.raises(RuntimeError, match="Pinned release media changed"):
            symbols["_vendor_files"](root)
        with pytest.raises(export["ExportError"], match="Pinned release media changed"):
            export["collect_release_files"](root, [name])
        (root / name).write_bytes(original)


def test_phraseldm_declares_the_upstream_source_utility_import():
    try:
        import tomllib
    except ModuleNotFoundError:
        tomllib = pytest.importorskip("tomli")
    from packaging.requirements import Requirement

    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    requirements = [Requirement(item) for item in project["optional-dependencies"]["phraseldm"]]
    utility = [item for item in requirements if item.name.lower() == "sonatautil"]
    assert len(utility) == 1
    assert utility[0].url == (
        "git+https://github.com/Sonata165/SonataUtil.git"
        "@1f0e46b3f67c1fe2f08c0ec1a6d1870cb75d7d00"
    )


def test_phraseldm_remiz_resource_is_declared_for_normal_wheel_packaging():
    try:
        import tomllib
    except ModuleNotFoundError:
        tomllib = pytest.importorskip("tomli")
    from importlib import resources

    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    names = project["tool"]["setuptools"]["package-data"]["arrietty.vendors.remiz_resources"]
    assert set(names) == {"dict_time_signature.yaml", "LICENSE", "UPSTREAM_NOTICE.md"}
    for name in names:
        assert resources.files("arrietty.vendors.remiz_resources").joinpath(name).is_file()
    assert "remi-z==0.7.4" in project["project"]["optional-dependencies"]["phraseldm"]
    assert "remi-z==0.7.4" in project["project"]["optional-dependencies"]["test"]
