from pathlib import Path, PurePosixPath

import pytest

from arrietty.backend_weight_source_data import _WEIGHT_SOURCES
from arrietty.config_music_captioning import MODELS

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("backend", MODELS)
def test_music_captioning_weight_sources_use_portable_evidence_without_revision_pins(backend):
    record = _WEIGHT_SOURCES[backend]
    assert record["supply_mode"] == "manual_download"
    has_unpinned = any(source["revision"] is None for source in record["sources"])
    if has_unpinned:
        assert record["unknowns"]
    else:
        assert all(isinstance(source["revision"], str) and len(source["revision"]) == 40 for source in record["sources"])
    main = {
        variant: source["url"]
        for source in record["sources"] if source["kind"] == "main_model"
        for variant in source["variant_ids"]
    }
    assert main == {variant: f"https://huggingface.co/{repo}" for variant, repo in MODELS[backend].items()}
    evidence = record["evidence"] + [ref for source in record["sources"] for ref in source["evidence"]]
    for ref in evidence:
        path = ref["path"]
        assert path.startswith(("src/", "configs/"))
        assert "\\" not in path and ".." not in PurePosixPath(path).parts
        assert (ROOT / path).is_file()
