from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tarfile
import zipfile

import pytest

import scripts.export_release as release_module
from scripts.export_release import ExportError, collect_release_files, export_release


def _source(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    (source / "src").mkdir(parents=True)
    (source / "src" / "app.py").write_text("print('safe')\n", encoding="utf-8")
    (source / "README.md").write_text("# Demo\n", encoding="utf-8")
    return source


def test_allowlist_excludes_runtime_outputs_and_unapproved_datasets(tmp_path):
    source = _source(tmp_path)
    (source / "output").mkdir(); (source / "output" / "run.json").write_text("{}")
    (source / "datasets").mkdir(); (source / "datasets" / "private.csv").write_text("private")
    fixture = Path(__file__).resolve().parents[1] / "datasets/audiox-example-manifest.csv"
    (source / "datasets" / "audiox-example-manifest.csv").write_bytes(fixture.read_bytes())
    (source / "frontend" / "browser-profile").mkdir(parents=True)
    (source / "frontend" / "browser-profile" / "History").write_text("private browsing state")
    (source / "src" / "weights.safetensors").write_bytes(b"weights")
    (source / "src" / "accident.log").write_text("local log")
    files = collect_release_files(source, ["src/app.py", "README.md", "output/run.json",
                                             "datasets/audiox-example-manifest.csv",
                                             "datasets/private.csv", "frontend/browser-profile/History",
                                             "src/weights.safetensors", "src/accident.log"])
    assert [name for name, _ in files] == [
        "README.md", "datasets/audiox-example-manifest.csv", "src/app.py",
    ]


def test_audiox_release_fixture_pin_rejects_changed_manifest(tmp_path):
    source = _source(tmp_path)
    datasets = source / "datasets"
    datasets.mkdir()
    (datasets / "audiox-example-manifest.csv").write_text(
        "audio_path,caption,video_path,audio_condition_path\nchanged.wav,changed,,\n",
        encoding="utf-8",
    )
    with pytest.raises(ExportError, match="Pinned release dataset fixture changed"):
        collect_release_files(source, ["datasets/audiox-example-manifest.csv"])


def test_internal_evidence_is_not_public_even_when_git_can_see_it(tmp_path):
    source = _source(tmp_path)
    evidence = source / "docs" / "internal" / "evidence" / "retained-run"
    evidence.mkdir(parents=True)
    (evidence / "README.md").write_text("historical audit record\n", encoding="utf-8")
    (evidence / "events.json").write_text("{}\n", encoding="utf-8")
    (evidence / "sample.wav").write_bytes(b"RIFF private run media")
    public = source / "docs" / "common" / "usage.md"
    public.parent.mkdir(parents=True)
    public.write_text("public release documentation\n", encoding="utf-8")

    files = collect_release_files(source, [
        "docs/internal/evidence/retained-run/README.md",
        "docs/internal/evidence/retained-run/events.json",
        "docs/internal/evidence/retained-run/sample.wav",
        "docs/common/usage.md",
    ])

    assert [name for name, _ in files] == ["docs/common/usage.md"]


def test_only_public_documentation_categories_are_exported(tmp_path):
    source = _source(tmp_path)
    documents = [
        ".dev/github-readiness-roadmap.md", "src/.dev/private.md",
        "docs/release-plan.md", "docs/text-music-coverage.json", "docs/models/future.md",
        "docs/backends/README.md", "docs/backends/other.md", "docs/backends/model/README.md", "docs/common/datasets.md",
    ]
    for name in documents:
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("document\n", encoding="utf-8")
    selected = {name for name, _ in collect_release_files(source, documents)}
    assert selected == {"docs/backends/README.md", "docs/backends/model/README.md", "docs/common/datasets.md"}


def test_local_release_artifacts_are_excluded_from_following_export(tmp_path):
    source = _source(tmp_path)
    first = source / "output/releases/one.zip"
    second = source / "output/releases/two.zip"
    export_release(source, first, candidates=["README.md"])
    export_release(source, second, candidates=["README.md", "output/releases/one.zip"])
    assert first.read_bytes() == second.read_bytes()


def test_export_rewrites_internal_links_without_changing_source_or_public_links(tmp_path):
    source = _source(tmp_path)
    public = source / "docs" / "common" / "backend.md"
    public.parent.mkdir(parents=True)
    original = (
        "See [private run](internal/evidence/run/README.md), "
        "![plot](../internal/evidence/run/plot.png), and docs/internal/notes.md.\n"
        "Keep [public](../release.md), [external](https://example.test/internal/page), "
        "and ![public image](plot.png).\n"
    )
    public.write_text(original, encoding="utf-8")
    output = tmp_path / "release.zip"

    export_release(source, output, candidates=["README.md", "docs/common/backend.md"])

    assert public.read_text(encoding="utf-8") == original
    with zipfile.ZipFile(output) as archive:
        released = archive.read("docs/common/backend.md").decode("utf-8")
        manifest = json.loads(archive.read("RELEASE-MANIFEST.json"))
    assert released.count("internal evidence not included in this distribution") == 3
    assert "private run (internal evidence not included in this distribution)" in released
    assert "plot (internal evidence not included in this distribution)" in released
    assert "docs/internal" not in released and "../internal" not in released
    assert "[public](../release.md)" in released
    assert "[external](https://example.test/internal/page)" in released
    assert "![public image](plot.png)" in released
    assert manifest["release_rewrites"] == {
        "files": [{"path": "docs/common/backend.md", "references": 3}],
        "notice": "internal evidence not included in this distribution",
        "policy": "excluded-internal-evidence-references",
    }


def test_export_rewrites_explicit_generator_source_but_not_unrelated_python(tmp_path):
    source = _source(tmp_path)
    generator = source / "scripts" / "generate_backend_docs.py"
    generator.parent.mkdir()
    generator.write_text(
        'NOTE = "See [evidence](../internal/evidence/run/README.md)."\n'
        'RAW = "docs/internal/evidence/run/README.md",\n',
        encoding="utf-8",
    )
    runtime = source / "src" / "runtime.py"
    runtime.write_text('VALUE = "internal/example is application data"\n', encoding="utf-8")
    original_runtime = runtime.read_bytes()
    output = tmp_path / "release.zip"

    export_release(source, output, candidates=[
        "README.md", "scripts/generate_backend_docs.py", "src/runtime.py",
    ])

    with zipfile.ZipFile(output) as archive:
        released_generator = archive.read("scripts/generate_backend_docs.py").decode("utf-8")
        released_runtime = archive.read("src/runtime.py").decode("utf-8")
    assert "evidence (internal evidence not included in this distribution)" in released_generator
    assert "../internal" not in released_generator
    assert 'RAW = "[internal evidence not included in this distribution]",' in released_generator
    assert released_runtime.encode("utf-8") == original_runtime


def test_git_inventory_omits_ignored_local_state(tmp_path):
    source = _source(tmp_path)
    (source / ".gitignore").write_text("output/\n*.log\n", encoding="utf-8")
    (source / "output").mkdir(); (source / "output" / "run.json").write_text("{}")
    (source / "src" / "debug.log").write_text("local")
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    subprocess.run(["git", "-C", str(source), "add", "README.md", "src/app.py", ".gitignore"], check=True)

    names = [name for name, _ in collect_release_files(source)]

    assert names == [".gitignore", "README.md", "src/app.py"]


def test_git_inventory_includes_nested_vendor_source_and_license_but_not_local_assets(tmp_path):
    source = _source(tmp_path)
    checkout = source / "vendor" / "Nested"
    checkout.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    subprocess.run(["git", "init", "-q", str(checkout)], check=True)
    (checkout / "model.py").write_text("class Model: pass\n", encoding="utf-8")
    (checkout / "LICENSE").write_text("test license\n", encoding="utf-8")
    (checkout / "weights.safetensors").write_bytes(b"weight")
    (checkout / "demo.wav").write_bytes(b"audio")
    (checkout / ".env").write_text("SECRET=private\n", encoding="utf-8")
    disabled = checkout / ".git_disabled" / "HEAD"
    disabled.parent.mkdir()
    disabled.write_text("ref: refs/heads/main\n", encoding="utf-8")

    names = {name for name, _ in collect_release_files(source)}

    assert {"vendor/Nested/model.py", "vendor/Nested/LICENSE"} <= names
    assert not any(
        name.endswith((".safetensors", ".wav", "/.env"))
        or "/.git/" in name or "/.git_disabled/" in name
        for name in names
    )


@pytest.mark.parametrize("root_name", ["Shao", "HQSVC", "SongEcho", "YingMusicSingerV1", "Tango"])
def test_release_export_excludes_user_provisioned_source(tmp_path, root_name):
    source = _source(tmp_path)
    shao = source / "vendor" / root_name
    other = source / "vendor" / "Licensed"
    shao.mkdir(parents=True)
    other.mkdir(parents=True)
    (shao / "decoder.py").write_text("class Decoder: pass\n", encoding="utf-8")
    (shao / "UPSTREAM_NOTICE.md").write_text("local notice\n", encoding="utf-8")
    (other / "LICENSE").write_text("permissive license\n", encoding="utf-8")

    names = {name for name, _ in collect_release_files(source, [
        f"vendor/{root_name}/decoder.py",
        f"vendor/{root_name}/UPSTREAM_NOTICE.md",
        "vendor/Licensed/LICENSE",
    ])}

    assert names == {"vendor/Licensed/LICENSE"}


def test_arrietty_export_forces_required_dataset_and_unicode_vendor_license(tmp_path):
    source = _source(tmp_path)
    (source / "src" / "arrietty").mkdir()
    exporter = source / "scripts" / "export_release.py"
    exporter.parent.mkdir()
    exporter.write_text("# release marker\n", encoding="utf-8")
    public_files = {"NOTICE", "Dockerfile", ".dockerignore", "notebooks/arrietty_demo.ipynb"}
    assert public_files <= release_module.REQUIRED_RELEASE_FILES
    assert all(release_module._allowed(name) for name in public_files)
    assert not release_module._allowed("notebooks/private.ipynb")
    required = {
        "datasets/folkrnn/cc0-example-v1.txt": b"M:4/4 K:C C D E F |\n",
        "vendor/RVC/MIT协议暨相关引用库协议": "license text\n".encode("utf-8"),
    }
    checkout = Path(__file__).resolve().parents[1]
    for relative in (
        *public_files,
        "datasets/audiox-example-manifest.csv",
        "datasets/audiox-example.wav",
        "datasets/LICENSE",
    ):
        required[relative] = (checkout / relative).read_bytes()
    for name in ("synthetic_phrase.wav", "synthetic_phrase.mid", "synthetic_phrase.txt", "LICENSE"):
        relative = "vendor/ArriettyExamples/" + name
        required[relative] = (checkout / relative).read_bytes()
    for relative in (
        "vendor/YuE/inference/xcodec_mini_infer/final_ckpt/config.yaml",
        "vendor/YuE/inference/xcodec_mini_infer/semantic_ckpts/hf_1_325000/config.json",
        "vendor/YuE/inference/xcodec_mini_infer/semantic_ckpts/hf_1_325000/preprocessor_config.json",
    ):
        required[relative] = (checkout / relative).read_bytes()
    for relative, data in required.items():
        path = source.joinpath(*relative.split("/"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    (source / ".gitignore").write_text("/datasets/**\n/vendor/RVC/**\n/vendor/ArriettyExamples/**\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    subprocess.run(
        ["git", "-C", str(source), "add", "README.md", "src/app.py", ".gitignore",
         "scripts/export_release.py"],
        check=True,
    )

    output = tmp_path / "required.zip"
    export_release(source, output)

    with zipfile.ZipFile(output) as archive:
        assert required.keys() <= set(archive.namelist())
        for relative, data in required.items():
            assert archive.read(relative) == data
        rows = archive.read("datasets/audiox-example-manifest.csv").decode("utf-8").splitlines()
        assert rows[1].split(",", 1)[0] == "audiox-example.wav"
        assert "datasets/audiox-example.wav" in archive.namelist()


def test_yue_release_metadata_is_exactly_pinned_and_neighbors_stay_excluded(tmp_path):
    source = _source(tmp_path)
    checkout = Path(__file__).resolve().parents[1]
    expected = {
        "vendor/YuE/inference/xcodec_mini_infer/final_ckpt/config.yaml",
        "vendor/YuE/inference/xcodec_mini_infer/semantic_ckpts/hf_1_325000/config.json",
        "vendor/YuE/inference/xcodec_mini_infer/semantic_ckpts/hf_1_325000/preprocessor_config.json",
    }
    for relative in expected:
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((checkout / relative).read_bytes())
    neighbor = source / "vendor/YuE/inference/xcodec_mini_infer/final_ckpt/other.yaml"
    neighbor.write_text("not release owned\n", encoding="utf-8")
    weight = source / "vendor/YuE/inference/xcodec_mini_infer/final_ckpt/ckpt_00360000.pth"
    weight.write_bytes(b"external weight")

    selected = {name for name, _ in collect_release_files(source, [*expected, str(neighbor.relative_to(source)), str(weight.relative_to(source))])}
    assert selected == expected
    changed = source / next(iter(expected))
    changed.write_bytes(changed.read_bytes() + b"changed")
    with pytest.raises(ExportError, match="Pinned YuE xcodec metadata changed"):
        collect_release_files(source, [changed.relative_to(source).as_posix()])


def test_rejects_traversal_and_symlink_escape(tmp_path):
    source = _source(tmp_path)
    outside = tmp_path / "outside.txt"; outside.write_text("outside")
    with pytest.raises(ExportError, match="traversal"):
        collect_release_files(source, ["../outside.txt", "src/app.py"])
    link = source / "src" / "link.py"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks are unavailable")
    with pytest.raises(ExportError, match="symlink"):
        collect_release_files(source, ["src/link.py"])


def test_rejects_credential_filename_and_secret_text(tmp_path):
    source = _source(tmp_path)
    credential = source / "src" / "credentials.json"; credential.write_text("{}")
    with pytest.raises(ExportError, match="Credential-like"):
        collect_release_files(source, ["src/credentials.json"])
    suspicious = source / "src" / "settings.txt"
    suspicious.write_text("api_key = 'Z9q7Lm4Px2Vk8Ns6Rt3Wc5Hy'\n", encoding="utf-8")
    with pytest.raises(ExportError, match="Potential credential"):
        collect_release_files(source, ["src/settings.txt"])


def test_scans_past_placeholder_and_recognizes_assembled_openai_key(tmp_path):
    source = _source(tmp_path)
    suspicious = source / "src" / "settings.txt"
    high_entropy = "R7mQ2vN9xK4pT8wL6cF3hJ5s"
    suspicious.write_text("api_key = 'example_placeholder_value'\nsecret = '" + high_entropy + "'\n")
    with pytest.raises(ExportError, match="Potential credential"):
        collect_release_files(source, ["src/settings.txt"])
    token_file = source / "src" / "token.txt"
    token_file.write_text("sk" + "-" + high_entropy)
    with pytest.raises(ExportError, match="Potential credential"):
        collect_release_files(source, ["src/token.txt"])


def test_nested_tool_state_is_excluded_without_removing_legitimate_cache_source(tmp_path):
    source = _source(tmp_path)
    (source / "src" / ".codex").mkdir()
    (source / "src" / ".codex" / "state.json").write_text("local")
    (source / "src" / "cache").mkdir()
    (source / "src" / "cache" / "implementation.py").write_text("CACHE = {}\n")
    files = collect_release_files(source, ["src/.codex/state.json", "src/cache/implementation.py"])
    assert [name for name, _ in files] == ["src/cache/implementation.py"]


def test_zip_is_deterministic_has_neutral_manifest_and_never_overwrites(tmp_path):
    source = _source(tmp_path)
    candidates = ["src/app.py", "README.md"]
    first, second = tmp_path / "one.zip", tmp_path / "two.zip"
    one = export_release(source, first, candidates=candidates)
    two = export_release(source, second, candidates=list(reversed(candidates)))
    assert first.read_bytes() == second.read_bytes()
    assert one["sha256"] == two["sha256"]
    with zipfile.ZipFile(first) as archive:
        assert set(archive.namelist()) == {"README.md", "src/app.py", "RELEASE-MANIFEST.json"}
        manifest = json.loads(archive.read("RELEASE-MANIFEST.json"))
    assert [item["path"] for item in manifest["files"]] == ["README.md", "src/app.py"]
    assert "author" not in json.dumps(manifest).lower() and "host" not in json.dumps(manifest).lower()
    with pytest.raises(ExportError, match="already exists"):
        export_release(source, first, candidates=candidates)


def test_manifest_and_archive_use_same_immutable_snapshot(tmp_path, monkeypatch):
    source = _source(tmp_path)
    original_manifest = release_module._manifest

    def mutate_after_snapshot(files, rewrites=None):
        manifest = original_manifest(files, rewrites)
        (source / "src" / "app.py").write_text("changed after snapshot\n", encoding="utf-8")
        return manifest

    monkeypatch.setattr(release_module, "_manifest", mutate_after_snapshot)
    output = tmp_path / "snapshot.zip"
    export_release(source, output, candidates=["src/app.py"])
    with zipfile.ZipFile(output) as archive:
        archived = archive.read("src/app.py")
        manifest = json.loads(archive.read("RELEASE-MANIFEST.json"))
    import hashlib
    assert manifest["files"][0]["sha256"] == hashlib.sha256(archived).hexdigest()
    assert archived != (source / "src" / "app.py").read_bytes()


def test_duplicate_candidates_create_one_archive_entry(tmp_path):
    source = _source(tmp_path)
    output = tmp_path / "deduplicated.zip"
    export_release(source, output, candidates=["README.md", "README.md", "src/app.py"])
    with zipfile.ZipFile(output) as archive:
        assert archive.namelist().count("README.md") == 1


def test_tar_is_deterministic_and_contains_no_git_metadata(tmp_path):
    source = _source(tmp_path)
    (source / ".git").mkdir(); (source / ".git" / "config").write_text("email = private@example.test")
    candidates = [".git/config", "README.md", "src/app.py"]
    first, second = tmp_path / "one.tar.gz", tmp_path / "two.tar.gz"
    export_release(source, first, candidates=candidates)
    export_release(source, second, candidates=candidates)
    assert first.read_bytes() == second.read_bytes()
    with tarfile.open(first, "r:gz") as archive:
        assert set(archive.getnames()) == {"README.md", "src/app.py", "RELEASE-MANIFEST.json"}


def test_output_inside_source_is_limited_to_excluded_release_root(tmp_path):
    source = _source(tmp_path)
    with pytest.raises(ExportError, match="output/releases"):
        export_release(source, source / "release.zip", candidates=["README.md"])
    with pytest.raises(ExportError, match="output/releases"):
        export_release(source, source / "docs" / "release.zip", candidates=["README.md"])


def test_repeated_in_tree_exports_do_not_include_prior_artifacts(tmp_path):
    source = _source(tmp_path)
    release_root = source / "output" / "releases"
    first, second = release_root / "one.zip", release_root / "two.zip"
    candidates = ["README.md", "src/app.py"]
    export_release(source, first, candidates=candidates)
    export_release(source, second, candidates=candidates + ["output/releases/one.zip"])
    assert first.read_bytes() == second.read_bytes()
    with zipfile.ZipFile(second) as archive:
        assert "output/releases/one.zip" not in archive.namelist()


def test_in_tree_release_root_must_not_be_a_symlink(tmp_path):
    source = _source(tmp_path)
    outside = tmp_path / "external-releases"; outside.mkdir()
    (source / "output").mkdir()
    try:
        (source / "output" / "releases").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks are unavailable")
    with pytest.raises(ExportError, match="symlink"):
        export_release(source, source / "output" / "releases" / "release.zip",
                       candidates=["README.md"])
