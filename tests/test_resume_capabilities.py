from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError
from arrietty.graph_templates import _template_graph
from arrietty.model_backends.registry import iter_backend_modules
from arrietty.training.resume_capabilities import (
    BACKEND_RESUME, resume_capability, resume_hidden_fields, validate_resume_support,
)


SUPPORTED = {
    "acemusic_flash", "acestep", "diffrhythm2", "heartlib", "midi_ddsp", "minimax_music3", "muse",
    "songbloom", "songgeneration", "stable_audio3", "yue2",
}


def config(backend, *, components="renderer", resume=True):
    return SimpleNamespace(
        trainer=SimpleNamespace(
            backend=backend, resume_from=Path("checkpoint") if resume else None,
        ),
        minimax_music3=SimpleNamespace(training_components=components),
    )


def test_capability_table_covers_exactly_implemented_backends():
    registered = {module.BACKEND for module in iter_backend_modules()}
    assert set(BACKEND_RESUME) == SUPPORTED
    assert SUPPORTED <= registered
    assert registered


@pytest.mark.parametrize("backend", sorted(SUPPORTED - {"minimax_music3"}))
def test_supported_backends_accept_resume(backend):
    validate_resume_support(config(backend))
    assert resume_capability(backend) is not None
    assert resume_hidden_fields(backend) == []


@pytest.mark.parametrize(
    "backend",
    sorted({module.BACKEND for module in iter_backend_modules()} - SUPPORTED),
)
def test_unsupported_backends_reject_and_hide_resume(backend):
    with pytest.raises(ConfigError, match=rf"{backend}.*trainer"):
        validate_resume_support(config(backend))
    assert resume_capability(backend) is None
    assert resume_hidden_fields(backend) == ["resume_from"]


@pytest.mark.parametrize("components", ["autoregressive", "joint"])
def test_minimax_ar_modes_accept_resume(components):
    validate_resume_support(config("minimax_music3", components=components))
    assert resume_capability("minimax_music3", training_components=components).kind == "partial"


def test_songbloom_resume_is_partial():
    capability = resume_capability("songbloom")
    assert capability is not None
    assert capability.kind == "partial"


def test_minimax_renderer_only_rejects_resume_but_keeps_control_for_ar_modes():
    with pytest.raises(ConfigError, match="renderer-only"):
        validate_resume_support(config("minimax_music3", components="renderer"))
    assert resume_capability("minimax_music3", training_components="renderer") is None
    assert resume_hidden_fields("minimax_music3") == []


@pytest.mark.parametrize("backend", sorted({module.BACKEND for module in iter_backend_modules()}))
def test_absent_resume_path_is_always_valid(backend):
    validate_resume_support(config(backend, resume=False))


@pytest.mark.parametrize("backend, hidden", [("musicgen", True), ("yue2", False)])
def test_training_template_hides_resume_only_when_never_supported(
    tmp_path, backend, hidden,
):
    graph = _template_graph(tmp_path, backend)
    node = next(item for item in graph["nodes"] if item["id"] == "checkpointing")
    assert ("resume_from" in node.get("hidden_fields", [])) is hidden
