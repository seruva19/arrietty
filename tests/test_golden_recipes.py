"""Acceptance tests for Golden Recipes (#9), CLI recipe command, Studio API, and offline A/B report."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import soundfile as sf
from starlette.testclient import TestClient

from arrietty.api import create_app
from arrietty.cli import build_parser
from arrietty.graph import compile_graph_spec
from arrietty.training.ab_report import (
    ABSamplePair,
    EpochCandidate,
    generate_base_vs_best_report,
    select_best_epoch,
)
from arrietty.training.golden_recipes import (
    RECIPE_IDS,
    TIER1_RECIPE_ALIASES,
    TIER1_RECIPE_BACKENDS,
    instantiate_golden_recipe_graph,
    list_golden_recipes,
    resolve_golden_recipe,
)
from arrietty.training.optimization_capabilities import auto_fit_vram_profile


def _write_tone(path: Path, freq_hz: float, *, sr: int = 48000, sec: float = 0.6, amp: float = 0.25) -> Path:
    t = np.linspace(0.0, sec, int(sr * sec), endpoint=False, dtype=np.float32)
    wave = amp * np.sin(2.0 * np.pi * freq_hz * t)
    stereo = np.stack([wave, wave], axis=-1)
    sf.write(str(path), stereo, sr)
    return path


def test_all_28_golden_recipe_backend_pairs_resolve_and_compile() -> None:
    recipes = list_golden_recipes()
    assert len(recipes) == 4
    assert {r["id"] for r in recipes} == set(RECIPE_IDS)

    all_backends = (*TIER1_RECIPE_BACKENDS, *TIER1_RECIPE_ALIASES.keys())
    assert len(all_backends) == 7  # 6 canonical + yue alias -> 28 pairs

    for recipe_id in RECIPE_IDS:
        for backend_id in all_backends:
            resolved = resolve_golden_recipe(recipe_id, backend_id, vram_gb=16.0)
            expected_vram = auto_fit_vram_profile(
                resolved.canonical_backend_id,
                16.0,
                run_mode="train",
                target_component=resolved.target_component,
            )
            assert resolved.vram_result["profile"]["quantization_mode"] == expected_vram["profile"]["quantization_mode"]
            assert resolved.training_config["quantization_mode"] == expected_vram["profile"]["quantization_mode"]
            graph = instantiate_golden_recipe_graph(recipe_id, backend_id, vram_gb=16.0)
            assert isinstance(graph, dict) and graph.get("nodes") and graph.get("edges")
            compiled = compile_graph_spec(graph)
            assert compiled.backend == resolved.canonical_backend_id


def test_acemusic_flash_target_component_fp8_handling() -> None:
    # DiT recipe on acemusic_flash should select target_component="dit" so fp8_scaled is allowed
    resolved = resolve_golden_recipe("style_genre", "acemusic_flash", vram_gb=16.0)
    assert resolved.target_component == "dit"
    assert resolved.training_config["quantization_mode"] == "fp8_scaled"


def test_cli_recipe_subcommand_parses() -> None:
    parser = build_parser()
    ns_list = parser.parse_args(["recipe", "list", "--json"])
    assert ns_list.command == "recipe"
    assert ns_list.recipe_command == "list"

    ns_inspect = parser.parse_args(["recipe", "inspect", "style_genre", "--backend", "acestep", "--vram", "24"])
    assert ns_inspect.recipe_command == "inspect"
    assert ns_inspect.backend == "acestep"

    ns_run = parser.parse_args(["recipe", "run", "artist_vocal", "--backend", "diffrhythm2", "--vram", "16", "--dry-run"])
    assert ns_run.recipe_command == "run"
    assert ns_run.dry_run is True


def test_studio_recipes_api_endpoints(tmp_path: Path) -> None:
    app = create_app(project_root=tmp_path, trusted_test_client=True)
    with TestClient(app) as client:
        resp = client.get("/api/studio/recipes")
        assert resp.status_code == 200
        body = resp.json()
        assert len(body["recipes"]) == 4

        inst = client.post(
            "/api/studio/recipes/instantiate",
            json={"recipe_id": "style_genre", "backend_id": "acestep", "vram_gb": 24},
        )
        assert inst.status_code == 200
        inst_body = inst.json()
        assert inst_body["recipe"]["id"] == "style_genre"
        assert inst_body["graph"]["nodes"]

        # Escaping dataset_path rejected
        bad = client.post(
            "/api/studio/recipes/instantiate",
            json={"recipe_id": "style_genre", "backend_id": "acestep", "dataset_path": "../../outside.csv"},
        )
        assert bad.status_code in (400, 403)


def test_select_best_epoch_and_offline_ab_report_security(tmp_path: Path) -> None:
    base_wav = _write_tone(tmp_path / "base.wav", 220.0)
    inaudible_wav = _write_tone(tmp_path / "ep1.wav", 220.5)
    audible_wav = _write_tone(tmp_path / "ep2.wav", 6500.0)

    # No qualifying candidate case
    no_qual = select_best_epoch([
        EpochCandidate(
            epoch=1,
            label="epoch-1",
            pairs=(ABSamplePair(prompt="warm jazz", seed=7, base_audio=base_wav, candidate_audio=inaudible_wav),),
        )
    ])
    assert no_qual.passed is False
    assert no_qual.best_epoch is None
    assert no_qual.verdict == "NO_QUALIFYING_CANDIDATE"

    # Qualifying candidate selected
    selection = select_best_epoch([
        EpochCandidate(
            epoch=1,
            label="epoch-1",
            pairs=(ABSamplePair(prompt="warm jazz", seed=7, base_audio=base_wav, candidate_audio=inaudible_wav),),
            quality_score=0.95,
        ),
        EpochCandidate(
            epoch=2,
            label="epoch-2",
            pairs=(ABSamplePair(prompt="warm jazz", seed=7, base_audio=base_wav, candidate_audio=audible_wav),),
            quality_score=0.80,
        ),
    ])
    assert selection.passed is True
    assert selection.best_epoch == 2
    assert selection.max_audible_delta_db >= 1.5

    # Offline report with XSS payload in title & prompt must escape safely and contain zero external URLs
    xss_prompt = '<script>alert("xss")</script><img src=x onerror=alert(1)>'
    res = generate_base_vs_best_report(
        [ABSamplePair(prompt=xss_prompt, seed=7, base_audio=base_wav, candidate_audio=audible_wav, label="pair-1")],
        tmp_path / "report_out",
        title='Report </script><script>evil()</script>',
        embed_audio=True,
    )
    assert res.passed is True
    assert res.audible_delta_db >= 1.5
    html_text = res.html_path.read_text(encoding="utf-8")
    assert "Content-Security-Policy" in html_text
    assert "default-src 'none'" in html_text
    assert "data:audio/wav;base64," in html_text
    assert '<script>alert("xss")</script>' not in html_text
    assert "<script>evil()</script>" not in html_text
    assert not re.search(r"https?://", html_text, re.IGNORECASE)
