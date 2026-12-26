"""CPU tests for sequential Best-of-N and zero-order inference search."""

from __future__ import annotations

import gc
import json
import math
import weakref
from pathlib import Path

import pytest
import soundfile as sf
import torch

from arrietty.artifact_contracts import AudioRef, Provenance
from arrietty.config import ConfigError, RunConfig
from arrietty.graph_catalog import _node_type_map
from arrietty.graph_compile import compile_graph_spec
from arrietty.graph_templates import _inference_template_graph
from arrietty.training import audio_utilities
from arrietty.training.inference_search import (
    PROPOSAL_MODES,
    resolve_equal_nfe_budget,
    sequential_best_of_n,
    zero_order_search,
)


class _CandidatePayload:
    """Weakref-trackable candidate payload used to prove O(1) peak buffer retention."""

    def __init__(self, tag: int, tensor: torch.Tensor) -> None:
        self.tag = tag
        self.tensor = tensor


@pytest.mark.parametrize(
    ("baseline_steps", "baseline_candidates", "search_candidates", "explicit_budget", "expected_steps"),
    [
        (32, 1, 4, 0, (8, 8, 8, 8)),
        (16, 2, 4, 0, (8, 8, 8, 8)),
        (16, 1, 3, 0, (6, 5, 5)),
        (16, 1, 5, 25, (5, 5, 5, 5, 5)),
    ],
)
def test_equal_nfe_budget_parity(
    baseline_steps: int,
    baseline_candidates: int,
    search_candidates: int,
    explicit_budget: int,
    expected_steps: tuple[int, ...],
) -> None:
    plan = resolve_equal_nfe_budget(
        baseline_steps=baseline_steps,
        baseline_candidates=baseline_candidates,
        search_candidates=search_candidates,
        total_nfe_budget=explicit_budget,
    )
    expected_total = explicit_budget if explicit_budget > 0 else baseline_steps * baseline_candidates
    assert plan.total_nfe_budget == expected_total
    assert plan.candidate_steps == expected_steps
    assert sum(plan.candidate_steps) == expected_total


def test_equal_nfe_budget_rejects_underfunded_or_nondivisible_strict() -> None:
    with pytest.raises(ConfigError, match="total_nfe_budget"):
        resolve_equal_nfe_budget(baseline_steps=3, baseline_candidates=1, search_candidates=4)
    with pytest.raises(ConfigError, match="not evenly divisible"):
        resolve_equal_nfe_budget(
            baseline_steps=10,
            baseline_candidates=1,
            search_candidates=3,
            require_exact_division=True,
        )


def test_sequential_best_of_n_monotonic_selection_and_o1_retention() -> None:
    live_refs: list[weakref.ReferenceType[_CandidatePayload]] = []
    peak_live_observed = 0
    scripted_scores = [0.20, 0.75, 0.55, 0.75, 0.92, 0.10]
    call_counter = 0

    def _alive_count() -> int:
        return sum(1 for ref in live_refs if ref() is not None)

    def _generate(cand_seed: int, step_nfe: int) -> _CandidatePayload:
        nonlocal call_counter, peak_live_observed
        # Before allocating the new candidate, at most `best_candidate` (1) may be alive.
        assert _alive_count() <= 1
        payload = _CandidatePayload(call_counter, torch.full((64,), float(cand_seed % 97) + step_nfe))
        call_counter += 1
        live_refs.append(weakref.ref(payload))
        peak_live_observed = max(peak_live_observed, _alive_count())
        return payload

    def _verify(payload: _CandidatePayload) -> dict[str, object]:
        nonlocal peak_live_observed
        peak_live_observed = max(peak_live_observed, _alive_count())
        val = scripted_scores[payload.tag]
        return {"score": val, "breakdown": {"quality": val}}

    result = sequential_best_of_n(
        _generate,
        _verify,
        seed=1234,
        search_candidates=6,
        baseline_steps=24,
        baseline_candidates=1,
    )
    gc.collect()

    assert result.nfe_parity is True
    assert result.target_nfe_budget == 24
    assert result.consumed_nfe == 24
    assert result.evaluated_candidates == 6
    assert result.best_index == 4
    assert result.best_score == pytest.approx(0.92)
    assert result.best_candidate.tag == 4
    # Tie at index 3 (0.75 == 0.75) must not displace earlier winner at index 1.
    accepted_indices = [rec.step_index for rec in result.history if rec.accepted_as_best]
    assert accepted_indices == [0, 1, 4]
    running_best = -math.inf
    for rec in result.history:
        if rec.accepted_as_best and rec.score is not None:
            assert rec.score > running_best
            running_best = rec.score

    # Strict O(1) peak candidate buffer invariant: never more than {best, current} = 2 alive, 1 at return.
    assert peak_live_observed <= 2
    assert result.peak_retained_candidates == 2
    assert result.final_retained_candidates == 1
    assert _alive_count() == 1


@pytest.mark.parametrize("proposal_mode", PROPOSAL_MODES)
def test_zero_order_search_deterministic_replay_nfe_parity_and_o1_buffer(proposal_mode: str) -> None:
    target = torch.tensor([0.6, -0.8, 0.5, -0.3, 0.9, -0.2, 0.4, 0.7], dtype=torch.float32)

    def _run_once(seed: int):
        live_refs: list[weakref.ReferenceType[_CandidatePayload]] = []

        def _generate(latent: torch.Tensor, step_nfe: int) -> _CandidatePayload:
            assert sum(1 for r in live_refs if r() is not None) <= 1
            payload = _CandidatePayload(step_nfe, latent.detach().clone())
            live_refs.append(weakref.ref(payload))
            assert sum(1 for r in live_refs if r() is not None) <= 2
            return payload

        def _verify(payload: _CandidatePayload) -> float:
            return float(torch.nn.functional.cosine_similarity(payload.tensor.unsqueeze(0), target.unsqueeze(0)).item())

        # Perturb global torch RNG before each call to prove isolated torch.Generator determinism.
        torch.manual_seed(seed * 13 + 7)
        _ = torch.randn(17)
        res = zero_order_search(
            _generate,
            _verify,
            noise_shape=(8,),
            seed=seed,
            search_candidates=6,
            baseline_steps=30,
            baseline_candidates=1,
            step_scale=0.4,
            step_scale_decay=0.9,
            proposal_mode=proposal_mode,
        )
        gc.collect()
        assert sum(1 for r in live_refs if r() is not None) == 1
        return res

    first = _run_once(2026)
    second = _run_once(2026)
    different = _run_once(2027)

    assert first.nfe_parity is True
    assert first.consumed_nfe == 30
    assert first.peak_retained_candidates == 2
    assert first.final_retained_candidates == 1
    assert torch.equal(first.best_candidate.tensor, second.best_candidate.tensor)
    assert first.best_score == pytest.approx(second.best_score)
    assert [r.score for r in first.history] == pytest.approx([r.score for r in second.history])
    assert not torch.equal(first.best_candidate.tensor, different.best_candidate.tensor)
    # Monotonic improvement over initial step 0.
    assert first.history[0].score is not None and first.best_score is not None
    assert first.best_score >= first.history[0].score


def test_verifier_error_fallback_partial_and_total() -> None:
    # Case 1: partial verifier failures (NaN + RuntimeError) keep best valid candidate.
    outcomes: list[object] = [RuntimeError("ASR timeout"), 0.42, float("nan"), 0.81, ValueError("DSP glitch")]

    def _gen_seq(seed_val: int, steps: int) -> dict[str, int]:
        return {"seed": seed_val, "steps": steps}

    idx_box = 0

    def _flaky_verify(_cand: dict[str, int]) -> float:
        nonlocal idx_box
        item = outcomes[idx_box]
        idx_box += 1
        if isinstance(item, Exception):
            raise item
        return float(item)

    partial = sequential_best_of_n(
        _gen_seq,
        _flaky_verify,
        seed=99,
        search_candidates=5,
        baseline_steps=20,
        verifier_fallback=True,
    )
    assert partial.status == "ok_partial_verifier_fallback"
    assert partial.fallback_used is True
    assert partial.verifier_failures == 3
    assert partial.best_index == 3
    assert partial.best_score == pytest.approx(0.81)
    assert partial.nfe_parity is True

    # Case 2: total verifier outage falls back cleanly to initial candidate 0 without crashing.
    total_fail = zero_order_search(
        lambda z, s: z.clone(),
        lambda _z: (_ for _ in ()).throw(RuntimeError("Reward server unreachable")),
        noise_shape=(4,),
        seed=7,
        search_candidates=3,
        baseline_steps=12,
        verifier_fallback=True,
    )
    assert total_fail.status == "fallback_unverified"
    assert total_fail.fallback_used is True
    assert total_fail.verifier_failures == 3
    assert total_fail.best_index == 0
    assert total_fail.best_score is None
    assert isinstance(total_fail.best_candidate, torch.Tensor)


def test_graph_inference_search_node_compilation_and_default_omission(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    defs = _node_type_map(project_root)
    assert "sequential_inference_search" in defs

    # Default RunConfig omits default search_* keys for backward-compatible serialization.
    default_payload = RunConfig("demo", tmp_path).to_dict()
    assert "search_mode" not in default_payload["eval"]

    # Connecting `sequential_inference_search` to live inference compiles equal-NFE settings + preview diagnostic.
    graph = _inference_template_graph(project_root, "acestep")
    for node in graph["nodes"]:
        if node["id"] == "checkpoint-stack":
            node["params"]["selected_checkpoint_path"] = str(tmp_path / "adapter")
            node["params"]["selected_checkpoint_step"] = 10
        elif node["id"] == "generation-prompt":
            node["params"]["steps"] = 24
            node["params"]["candidate_count"] = 1
    graph["nodes"].append(
        {
            "id": "seq-search",
            "type": "sequential_inference_search",
            "params": {
                "search_mode": "zero_order",
                "search_candidates": 4,
                "search_total_nfe_budget": 0,
                "search_step_scale": 0.25,
                "search_proposal_mode": "slerp",
                "search_verifier_fallback": True,
            },
        }
    )
    graph["edges"].append(
        {
            "source": "seq-search",
            "source_port": "search",
            "target": "inference",
            "target_port": "search",
        }
    )
    compiled = compile_graph_spec(graph, project_root=project_root)
    assert compiled.config.eval.search_mode == "zero_order"
    assert compiled.config.eval.search_candidates == 4
    assert compiled.config.eval.search_step_scale == pytest.approx(0.25)
    assert compiled.config.eval.search_proposal_mode == "slerp"
    preview = next(d for d in compiled.diagnostics if d["kind"] == "inference_search_preview")
    assert preview["total_nfe_budget"] == 24
    assert preview["candidate_steps"] == [6, 6, 6, 6]

    # Round-trip serialization preserves non-default search settings.
    restored = RunConfig.from_dict(compiled.config.to_dict(), base_dir=project_root, validate=False)
    assert restored.eval.search_mode == "zero_order"
    assert restored.eval.search_proposal_mode == "slerp"


def test_best_of_n_select_sequential_utility_execution(tmp_path: Path) -> None:
    provenance = Provenance(source="test")
    inputs = []
    amplitudes = [0.02, 0.22, 0.08]
    for idx, amp in enumerate(amplitudes):
        wav = tmp_path / f"cand_{idx}.wav"
        t = torch.linspace(0, 1.0, 24000)
        wave = torch.stack([amp * torch.sin(2 * math.pi * 220.0 * t), amp * torch.sin(2 * math.pi * 221.0 * t)], dim=-1)
        sf.write(wav, wave.numpy(), 24000)
        inputs.append((None, AudioRef(path=str(wav), sample_rate_hz=24000, channels=2, provenance=provenance)))

    plan = audio_utilities.AudioUtilityPlan(
        node_type="best_of_n_select",
        params={
            "reward_components": "dsp_loudness,dsp_clipping",
            "selection_strategy": "sequential_best_of_n",
            "nfe_per_candidate": 8,
            "total_nfe_budget": 24,
            "verifier_fallback": True,
            "emit_preference_pairs": True,
            "ranked_pairs": True,
        },
    )
    out_dir = tmp_path / "seq_select"
    _ann, selected_audio, _files = audio_utilities.execute_audio_utility(
        plan, out_dir, None, provenance, lambda: None, upstream_inputs=inputs
    )
    assert Path(selected_audio.path).is_file()
    report = json.loads((out_dir / "selection_report.json").read_text(encoding="utf-8"))
    assert report["inference_search"]["mode"] == "sequential_best_of_n"
    assert report["inference_search"]["nfe_parity"] is True
    assert report["inference_search"]["consumed_nfe"] == 24
    assert report["inference_search"]["peak_retained_candidates"] == 2


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        ("search_candidates", True),
        ("search_total_nfe_budget", True),
        ("search_step_scale", True),
        ("search_verifier_fallback", "false"),
    ],
)
def test_direct_eval_config_rejects_non_strict_search_types(tmp_path: Path, field_name: str, bad_value: object) -> None:
    from arrietty.config import load_run_config

    cfg = load_run_config(Path("configs/acemusic_flash/example.yaml"))
    setattr(cfg.eval, field_name, bad_value)
    with pytest.raises(ConfigError):
        cfg.validate()


def test_overflow_step_scale_prompt_suite_budget_and_runtime_search_dispatch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from threading import Event
    from types import SimpleNamespace

    from arrietty.config import load_run_config
    from arrietty.configs.eval import EvalConfig
    from arrietty.prompt_suites import PromptSuite
    from arrietty.training import runtime_execute
    from arrietty.training.evaluation_grid import GridRenderRequest
    from arrietty.training.evaluation_grid_config import map_grid_render_config, validate_grid_mapping

    # 1. Huge int (10**400) on search_step_scale converts OverflowError -> ConfigError.
    with pytest.raises(ConfigError, match="search_step_scale"):
        EvalConfig.from_dict({"search_step_scale": 10**400}, base_dir=tmp_path)
    cfg = load_run_config(Path("configs/acemusic_flash/example.yaml"))
    cfg.eval.search_step_scale = 10**400  # type: ignore[assignment]
    with pytest.raises(ConfigError, match="search_step_scale"):
        cfg.validate()

    # 2. PromptSuite validation & map_grid_render_config inherit steps * candidate_count budget.
    suite_cfg = load_run_config(Path("configs/acemusic_flash/example.yaml"))
    suite_cfg.run_mode = "generate"
    suite_cfg.trainer.checkpoints_dir = tmp_path / "ckpts"
    suite_cfg.eval.adapter_path = tmp_path / "adapter"
    suite_cfg.eval.steps = 8
    suite_cfg.eval.candidate_count = 3
    suite_cfg.eval.search_mode = "sequential_best_of_n"
    suite_cfg.eval.search_candidates = 12
    suite_cfg.eval.search_total_nfe_budget = 0
    suite_cfg.eval.prompt_suite = PromptSuite.from_dict(
        {
            "version": 1,
            "suite_id": "search-suite",
            "cases": [{"id": "c1", "style_prompt": "warm pad", "seeds": [11]}],
        }
    )
    suite_cfg.validate()
    validated = validate_grid_mapping(suite_cfg.eval.prompt_suite, suite_cfg, suite_base=tmp_path)
    case = validated.suite.cases[0]
    req = GridRenderRequest(
        suite_id=validated.suite.suite_id,
        suite_revision=validated.suite.revision,
        source_case_id=case.id,
        source_case_revision=case.revision,
        case_id="grid-c1",
        render_id="r1",
        checkpoint_identity="id1",
        checkpoint_path=(tmp_path / "adapter").resolve(),
        checkpoint_step=10,
        checkpoint_label="step-10",
        seed=11,
        adapter_strength=1.0,
        variant="adapter",
        base_identity=None,
        style_prompt=case.style_prompt,
        lyrics=case.lyrics,
        reference_audio=case.reference_audio,
        duration_seconds=case.duration_seconds,
        steps=case.steps,
        cfg_strength=case.cfg_strength,
        output_dir=(tmp_path / "grid_case").resolve(),
    )
    mapped = map_grid_render_config(
        suite_cfg, req, validated=validated, resolved_adapter_path=tmp_path / "adapter"
    )
    assert mapped.eval.candidate_count == 1
    assert mapped.eval.search_total_nfe_budget == 24

    # 3. Runtime search dispatch executes equal-NFE trials, discards losing scratch dirs, and writes receipt.
    seen_trials: list[tuple[int, int, Path]] = []

    def _fake_contract(_backend: str, operation: str) -> tuple[str, str, str]:
        assert operation == "generate"
        return ("native", "fake_search_mod", "fake_gen")

    def _fake_native(managed_obj, trial_cfg, _label, _mod, _fn, *, run_dir=None):
        del managed_obj, _label, _mod, _fn
        out_target = Path(trial_cfg.eval.audio_output)
        out_target.parent.mkdir(parents=True, exist_ok=True)
        wav_path = out_target if out_target.suffix else (out_target / "render.wav")
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        idx = len(seen_trials)
        seen_trials.append((int(trial_cfg.eval.seed), int(trial_cfg.eval.steps), Path(run_dir)))
        # Trial 2 gets optimal loudness (~ -14 LUFS, unclipped); others are near-silent.
        amp = 0.24 if idx == 2 else 0.005
        t = torch.linspace(0.0, 1.0, 24000)
        wave = torch.stack(
            [amp * torch.sin(2 * math.pi * 220.0 * t), amp * torch.sin(2 * math.pi * 277.18 * t)],
            dim=-1,
        )
        sf.write(str(wav_path), wave.numpy(), 24000)

    monkeypatch.setattr(runtime_execute, "_runtime_contract", _fake_contract)
    monkeypatch.setattr(runtime_execute, "_execute_native_trainer", _fake_native)
    monkeypatch.setattr(runtime_execute, "emit_run_event", lambda *_a, **_kw: None)

    for mode in ("sequential_best_of_n", "zero_order"):
        seen_trials.clear()
        run_root = tmp_path / f"run_{mode}"
        run_root.mkdir(parents=True, exist_ok=True)
        dest_wav = run_root / "final_selected.wav"
        exec_cfg = load_run_config(Path("configs/acemusic_flash/example.yaml"))
        exec_cfg.run_mode = "generate"
        exec_cfg.output_dir = tmp_path
        exec_cfg.eval.output_policy = "legacy_explicit"
        exec_cfg.eval.audio_output = dest_wav
        exec_cfg.eval.steps = 12
        exec_cfg.eval.candidate_count = 2
        exec_cfg.eval.search_mode = mode
        exec_cfg.eval.search_candidates = 4
        exec_cfg.eval.search_total_nfe_budget = 0
        managed = SimpleNamespace(
            record=SimpleNamespace(
                run_id=f"id-{mode}",
                output_dir=run_root,
                sample_dir=run_root / "samples",
                status="running",
                stage="generate",
                run_mode="generate",
            ),
            stop_event=Event(),
        )
        runtime_execute._execute_generate(managed, exec_cfg)
        assert dest_wav.is_file()
        assert len(seen_trials) == 4
        assert sum(steps for _, steps, _ in seen_trials) == 24
        # Every scratch trial directory must have been cleaned up on exit.
        assert all(not trial_dir.exists() for _, _, trial_dir in seen_trials)
        receipt = json.loads((run_root / "inference_search_receipt.json").read_text(encoding="utf-8"))
        assert receipt["mode"] == mode
        assert receipt["nfe_parity"] is True
        assert receipt["consumed_nfe"] == 24
        assert receipt["best_index"] == 2
        assert receipt["peak_retained_candidates"] == 2
