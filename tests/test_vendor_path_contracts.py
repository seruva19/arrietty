from __future__ import annotations

import ast
import os
from pathlib import Path
import random

import pytest


ROOT = Path(__file__).resolve().parents[1]

CLAP_UTILS = (
    "vendor/Llambada/models/base/tokenizers/laion_clap/clap_module/utils.py",
    "vendor/MusicLDM/interface/src/clap/clap_module/utils.py",
    "vendor/Mustango/audioldm/clap/open_clip/utils.py",
    "vendor/OpenMusic/audioldm_train/modules/clap/open_clip/utils.py",
)

SONG_EXTRACTORS = (
    "vendor/SongGeneration/codeclm/tokenizer/Flow1dVAE/extract_codes_stereo_7_1x1_and_sep_npy.py",
    "vendor/SongGeneration/codeclm/tokenizer/Flow1dVAE/extract_codes_stereo_7_1x1_sep.py",
    "vendor/SongGeneration/codeclm/tokenizer/Flow1dVAE/extract_codes_stereo_7_1x2.py",
    "vendor/SongGeneration/codeclm/tokenizer/Flow1dVAE/extract_codes_stereo_7_1x4.py",
    "vendor/SongGeneration/codeclm/tokenizer/Flow1dVAE/extract_codes_stereo_7_1x4_ds.py",
)

SONG_ARGUMENTS = {
    SONG_EXTRACTORS[0]: ("json_path", "data_root"),
    SONG_EXTRACTORS[1]: ("json_path", "outdir", "data_root"),
    SONG_EXTRACTORS[2]: ("json_path", "outdir", "data_root"),
    SONG_EXTRACTORS[3]: ("json_path", "outdir", "data_root"),
    SONG_EXTRACTORS[4]: ("json_path", "outdir", "ds", "data_root"),
}

YUE_SOUNDSTREAM = (
    "vendor/YuE/inference/xcodec_mini_infer/models/soundstream_hubert_new.py"
)


def _load_function(relative_path: str, function_name: str, namespace: dict):
    source_path = ROOT / relative_path
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    function = next(
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == function_name
    )
    module = ast.Module(body=[function], type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, str(source_path), "exec"), namespace)
    return namespace[function_name]


@pytest.mark.parametrize("relative_path", CLAP_UTILS)
def test_local_clap_manifest_uses_explicit_dataset_root(tmp_path, relative_path):
    manifest = tmp_path / "manifest.txt"
    manifest.write_text(
        "pipe:aws s3 cp s3://s-laion-audio/webdataset_tar/train/0001.tar\n",
        encoding="utf-8",
    )
    dataset_root = tmp_path / "webdataset_tar"
    get_paths = _load_function(
        relative_path,
        "get_tar_path_from_txts",
        {"pathlib": __import__("pathlib"), "random": random},
    )

    assert get_paths(str(manifest), islocal=True, dataset_path=dataset_root) == [
        str(dataset_root / "train" / "0001.tar")
    ]
    with pytest.raises(ValueError, match="dataset_path"):
        get_paths(str(manifest), islocal=True)


@pytest.mark.parametrize("relative_path", CLAP_UTILS)
def test_remote_clap_manifest_mapping_is_unchanged(tmp_path, relative_path):
    manifest = tmp_path / "manifest.txt"
    manifest.write_text("s3://bucket/0001.tar\n", encoding="utf-8")
    get_paths = _load_function(
        relative_path,
        "get_tar_path_from_txts",
        {"pathlib": __import__("pathlib"), "random": random},
    )

    assert get_paths(str(manifest), islocal=False) == ["s3://bucket/0001.tar -"]


@pytest.mark.parametrize("relative_path", SONG_EXTRACTORS)
def test_song_extractor_prefers_direct_path_then_explicit_root(tmp_path, relative_path):
    resolve_path = _load_function(
        relative_path,
        "resolve_item_path",
        {"os": os},
    )
    direct = tmp_path / "direct.wav"
    direct.write_bytes(b"")
    dataset_root = tmp_path / "dataset"

    assert resolve_path(str(direct), str(dataset_root)) == str(direct)
    assert resolve_path("nested/song.wav", str(dataset_root)) == os.path.join(
        str(dataset_root), "nested/song.wav"
    )


@pytest.mark.parametrize("relative_path,argument_names", SONG_ARGUMENTS.items())
def test_song_extractor_missing_data_root_has_named_usage(relative_path, argument_names):
    require_args = _load_function(
        relative_path,
        "require_cli_args",
        {"os": os},
    )
    provided_without_root = ["extract.py", *argument_names[:-1]]

    with pytest.raises(SystemExit, match=r"Usage: .*<data_root>"):
        require_args(provided_without_root, argument_names)

    require_args(["extract.py", *argument_names], argument_names)
    require_args(["extract.py", *argument_names, "ignored-extra"], argument_names)

    tree = ast.parse((ROOT / relative_path).read_text(encoding="utf-8"))
    main_guard = next(node for node in tree.body if isinstance(node, ast.If))
    first_call = main_guard.body[0].value
    assert isinstance(first_call, ast.Call)
    assert isinstance(first_call.func, ast.Name)
    assert first_call.func.id == "require_cli_args"


def test_yue_semantic_model_path_is_module_relative():
    source_path = ROOT / YUE_SOUNDSTREAM
    semantic_path = _load_function(
        YUE_SOUNDSTREAM,
        "semantic_model_path",
        {"Path": Path, "__file__": str(source_path)},
    )()

    assert semantic_path == (
        source_path.resolve().parent.parent
        / "semantic_ckpts"
        / "hf_1_325000"
    )

    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    loads = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "from_pretrained"
    ]
    assert any("semantic_model_path" in ast.dump(call.args[0]) for call in loads)
