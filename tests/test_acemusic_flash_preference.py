import json
import subprocess
import sys
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
import yaml
from starlette.testclient import TestClient

import test_acemusic_flash as fixtures
import test_review_pairs as reviews
from arrietty.config import ConfigError, load_run_config
from arrietty.config_acemusic_flash import AceMusicFlashConfig, PREFERENCE_FIELDS
from arrietty.graph_compile import compile_graph_spec
from arrietty.model_backends import acemusic_flash as backend
from arrietty.training import acemusic_flash as flash
from arrietty.training import acemusic_flash_preference as pref
from arrietty.training.acemusic_flash_peft import LoRALinear
from arrietty.training.acemusic_flash_rewards import CompositeRewardScorer, RewardConfig

small_encoder = fixtures.small_encoder
tiny_dit = fixtures.tiny_dit
joint_training = fixtures.joint_training
paired_environment = reviews.paired_environment
FOLDER = Path(__file__).parents[1] / "configs/acemusic_flash"


def test_export_and_current_store(paired_environment, tmp_path):
    app, refs, paths, _, _ = paired_environment
    with TestClient(app(), base_url="http://127.0.0.1") as client:
        assignment = reviews._create(client, [refs["a"], refs["b"]]).json()
        key = assignment["assignment_id"]
        route = f"/api/reviews/blind/{key}/"
        label = assignment["labels"][0]["label"]
        assert client.post(route + "decision", json={"label": label, "expected_version": 1}).status_code == 200
        export = "/api/reviews/export-preference"
        body = {"assignment_id": key, "expected_version": 2}
        assert client.post(export, json=body).status_code == 400
        revealed = client.post(route + "reveal", json={"expected_version": 2}).json()
        for version in (3.0, True, "3", -1, None):
            assert client.post(export, json={**body, "expected_version": version}).status_code == 400
        assert client.post(export, json=body).status_code == 409
        response = client.post(export, json={**body, "expected_version": 3})
        assert response.status_code == 200, response.text
        file = tmp_path / "export.jsonl"
        file.write_bytes(response.content)
        (pair,) = pref.load_preference_dataset(file)
        assert {pair.chosen_audio, pair.rejected_audio} == {paths["a"], paths["b"]}
        assert pair.prompt == "same" and pair.metadata["seed"] == "7"
        from arrietty.training.review_store import ReviewStore

        assert pref.export_review_decisions_to_preference_jsonl(ReviewStore(tmp_path)) == response.text
        assert pref.load_preference_dataset(reviews_dir=tmp_path) == [pair]
        dataset = tmp_path / "datasets"
        dataset.mkdir()
        raw = dataset / "decisions.jsonl"
        record = revealed["decision_record"]
        assert record["visibility"] == "revealed"
        assert set(record["chosen_ref"]) == {"run_id", "artifact_id"}
        raw.write_text(json.dumps(record))
        assert pref.load_preference_dataset(raw, project_root=tmp_path) == [pair]
        assert pref.load_preference_dataset(reviews_dir=raw, project_root=tmp_path) == [pair]
        # A registry entry in another project cannot authorize this project's run output.
        foreign = tmp_path / "foreign"
        (foreign / "output").mkdir(parents=True)
        registry = Path("output/run-registry.json")
        (foreign / registry).write_bytes((tmp_path / registry).read_bytes())
        with pytest.raises(ConfigError, match="outside"):
            pref.load_preference_dataset(raw, project_root=foreign)
        for change in (
            dict(visibility="blind", candidates=None),
            dict(candidates=None),
            dict(candidates=[{}]),
            dict(choice_label="bad"),
            dict(chosen_ref={}),
        ):
            raw.write_text(json.dumps({**record, **change}))
            with pytest.raises(ConfigError):
                pref.load_preference_dataset(raw, project_root=tmp_path)
        config = tmp_path / "output" / refs["a"]["run_id"] / "config.resolved.yaml"
        for invalid in ("", "[", "[]", "eval: []", "eval: {prompt_suite: 7}", "eval: {prompt_suite: {cases: [null]}}"):
            config.write_text(invalid)
            assert client.post(export, json={**body, "expected_version": 3}).status_code == 400
        assert client.post(route + "decision", json={"expected_version": 3, "label": None}).status_code == 200
        assert pref.load_preference_dataset(reviews_dir=tmp_path) == []


@pytest.fixture
def revealed_decision(paired_environment, monkeypatch):
    # Both subprocesses should load the same checkout as pytest.
    monkeypatch.setenv("PYTHONPATH", str(Path(pref.__file__).parents[2]))
    app, refs, *_ = paired_environment
    with TestClient(app(), base_url="http://127.0.0.1") as client:
        pair = reviews._create(client, [refs["a"], refs["b"]]).json()
        key = pair["assignment_id"]
        route = f"/api/reviews/blind/{key}/"
        body = {"label": pair["labels"][0]["label"], "expected_version": 1}
        assert client.post(route + "decision", json=body).status_code == 200
        response = client.post(route + "reveal", json={"expected_version": 2})
        assert response.status_code == 200
        return response.json()["decision_record"]


def test_headless_review_dataset(revealed_decision, paired_environment, tmp_path):
    _, refs, paths, *_ = paired_environment
    raw = tmp_path / "datasets" / "decisions.jsonl"
    raw.parent.mkdir()
    raw.write_text(json.dumps(revealed_decision), encoding="utf-8")
    chosen = "a" if revealed_decision["chosen_ref"] == refs["a"] else "b"
    rejected = "b" if chosen == "a" else "a"
    script = """
import sys
from pathlib import Path
sys.modules["starlette"] = sys.modules["fastapi"] = None
from arrietty.training.acemusic_flash_preference import load_preference_dataset

root, chosen, rejected = map(Path, sys.argv[1:])
for source in (root / "datasets" / "decisions.jsonl", root):
    (pair,) = load_preference_dataset(reviews_dir=source, project_root=root)
    assert (pair.chosen_audio, pair.rejected_audio) == (chosen, rejected)
    assert set(pair.metadata["chosen_ref"]) == {"run_id", "artifact_id"}
assert "arrietty.api_reviews" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script, tmp_path, paths[chosen], paths[rejected]], check=True, timeout=30)


def test_core_only_export(revealed_decision, tmp_path):
    key = revealed_decision["assignment_id"]

    # Start clean so cached training imports cannot hide an optional dependency.
    script = """
import sys
from pathlib import Path
from types import SimpleNamespace
for name in ("torch", "numpy", "soundfile"):
    sys.modules[name] = None
from starlette.applications import Starlette
from starlette.testclient import TestClient
from arrietty.api_reviews import build_review_routes
from arrietty.training.run_store import RunStore
from arrietty.server_security import project_scoped_path
root = Path(sys.argv[1])
manager = SimpleNamespace(get_run=RunStore(root).get)
routes = build_review_routes(root, manager, lambda p: project_scoped_path(p, root, label="output"))
with TestClient(Starlette(routes=routes), base_url="http://127.0.0.1") as client:
    body = {"assignment_id": sys.argv[2], "expected_version": 3}
    response = client.post("/api/reviews/export-preference", json=body)
    assert response.status_code == 200, response.text
    assert response.json()["chosen_audio"] != response.json()["rejected_audio"]
"""
    subprocess.run([sys.executable, "-c", script, str(tmp_path), key], check=True, timeout=30)


def test_studio_export_compile_dispatch_dataset(paired_environment, tmp_path):
    from arrietty.training.runtime import TrainerManager

    app, refs, paths, *_ = paired_environment
    with TestClient(app(), base_url="http://127.0.0.1") as client:
        pair = reviews._create(client, [refs["a"], refs["b"]]).json()
        key = pair["assignment_id"]
        route = f"/api/reviews/blind/{key}/"
        body = {"label": pair["labels"][0]["label"], "expected_version": 1}
        assert client.post(route + "decision", json=body).status_code == 200
        assert client.post(route + "reveal", json={"expected_version": 2}).status_code == 200
        response = client.post("/api/reviews/export-preference", json={"assignment_id": key, "expected_version": 3})
        assert response.status_code == 200
    dataset = tmp_path / "datasets/preferences.jsonl"
    dataset.parent.mkdir(exist_ok=True)
    dataset.write_bytes(response.content)
    graph = json.loads((FOLDER / "workflow-preference-rl-simpo-crpo.json").read_text())
    compiled = compile_graph_spec(graph, project_root=tmp_path)
    snapshot = tmp_path / "snapshots/compiled.yaml"
    snapshot.parent.mkdir()
    assert "_project_root" not in compiled.yaml_text
    snapshot.write_text(compiled.yaml_text, encoding="utf-8")
    manager = TrainerManager(tmp_path)
    (record,), _, _ = pref._dataset(manager._load_run_config(snapshot))
    assert {record.chosen_audio, record.rejected_audio} == {paths["a"], paths["b"]}

    # A config cannot widen the manager's project scope.
    payload = yaml.safe_load(compiled.yaml_text)
    payload["acemusic_flash"]["_project_root"] = str(tmp_path)
    snapshot.write_text(yaml.safe_dump(payload), encoding="utf-8")
    with pytest.raises(ConfigError, match="outside"):
        pref._dataset(TrainerManager(snapshot.parent)._load_run_config(snapshot))
    with pytest.raises(ConfigError, match="outside"):
        pref.load_preference_dataset(dataset, project_root=snapshot.parent, reviews_dir=tmp_path)


def test_media_scope_and_eager_validation(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    path = dataset / "pairs.jsonl"
    outside = tmp_path / "outside.wav"
    outside.touch()
    (dataset / "a.wav").touch()
    for audio in ("../outside.wav", str(outside), "missing.wav", "."):
        for fields in (
            dict(audio=audio, is_desirable=True),
            dict(chosen_audio="a.wav", rejected_audio=audio),
            dict(candidates=["a.wav", audio]),
        ):
            path.write_text(json.dumps(dict(prompt="pop", **fields)))
            with pytest.raises(ConfigError, match="outside|Missing"):
                pref.load_preference_dataset(path, scorer=object(), auto_candidates_per_prompt=2)
    path.write_text(json.dumps(dict(prompt="pop", audio="../outside.wav", is_desirable=True)))
    with pytest.raises(ConfigError, match="outside"):
        pref.load_preference_dataset(path, project_root=tmp_path)
    path.write_text(json.dumps(dict(prompt="pop", audio=str(outside), is_desirable=True)))
    for root in ("project_root", "manifest_root"):
        assert pref.load_preference_dataset(path, **{root: tmp_path})[0].audio == outside


@pytest.mark.parametrize("bad,field", [
    ({"metadata": 7}, "metadata"),
    ({"lyrics": ["text"]}, "lyrics"),
    ({"weight": 10**400}, "weight"),
    ({"weight": float("inf")}, "weight"),
    ({"weight": float("nan")}, "weight"),
    ({"weight": 1e30}, "weight"),
    ({"weight": True}, "weight"),
    ({"token_mask": [1, "bad"]}, "token_mask"),
    ({"token_mask": [True]}, "token_mask"),
    ({"token_mask": [float("inf")]}, "token_mask"),
    ({"token_mask": [-1]}, "token_mask"),
    ({"token_mask": [[1]]}, "token_mask"),
    ({"token_mask": [0]}, "token_mask"),
])
def test_invalid_preference_fields_report_line_before_scoring(tmp_path, bad, field):
    path = tmp_path / "feedback.jsonl"
    for name in ("a.wav", "b.wav"):
        (tmp_path / name).touch()
    scorer = SimpleNamespace(score=lambda *a, **k: pytest.fail("invalid candidate reached scorer"))
    for fields in (
        dict(candidates=["a.wav", "b.wav"]),
        dict(audio="a.wav", is_desirable=True),
        dict(chosen_audio="a.wav", rejected_audio="b.wav"),
    ):
        path.write_text("\n" + json.dumps(dict(prompt="pop", **fields, **bad)))
        with pytest.raises(ConfigError, match=f"line 2.*{field}"):
            pref.load_preference_dataset(path, scorer=scorer, auto_candidates_per_prompt=2)


def test_auto_and_hybrid(tmp_path):
    paths = [tmp_path / f"{i}.wav" for i in range(4)]
    for i, path in enumerate(paths):
        sf.write(path, np.full(480, i / 10), 48000)
    scorer = CompositeRewardScorer(
        RewardConfig(("audiobox", "clap")), hooks={"audiobox": lambda x: x.mean(), "clap": lambda x, p: x.mean()}
    )
    options = dict(prompt="strings", scorer=scorer)
    (best,) = pref.build_auto_preference_pairs(paths, **options)
    assert best.chosen_audio == paths[-1] and best.rejected_audio == paths[0]
    assert best.weight == pytest.approx(best.chosen_score - best.rejected_score)
    assert pref.build_auto_preference_pairs(paths, **options, preference_min_margin=10) == []
    file = tmp_path / "pairs.jsonl"
    rows = [
        dict(prompt="pop", lyrics="la", chosen_audio="0.wav", rejected_audio="1.wav"),
        dict(prompt="strings", candidates=[p.name for p in paths]),
    ]
    file.write_text("\n".join(map(json.dumps, rows)))
    human, auto = pref.load_preference_dataset(file, scorer=scorer)
    assert human.weight == 2 and human.lyrics == "la" and auto == best
    assert pref.load_preference_dataset(file, preference_source="auto", scorer=scorer) == [best]
    file.write_text(json.dumps({**rows[1], "is_desirable": True}))
    with pytest.raises(ConfigError, match="line 1.*Candidate groups"):
        pref.load_preference_dataset(file, scorer=object())


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_token_objectives(dtype):
    w = torch.tensor([-2.0, 0.0], dtype=dtype, requires_grad=True)
    l = torch.tensor([-6.0, -2.0], dtype=dtype, requires_grad=True)
    loss = pref.simpo_loss(w, l, 2, 3)
    assert loss < pref.simpo_loss(l, w, 3, 2)
    assert loss.item() == pytest.approx(torch.nn.functional.softplus(torch.tensor([-1.0, -1 / 3])).mean().item())
    orpo = pref.orpo_loss(w, l, 2, 3)
    x, y = -1.0, -2.0
    odds_gap = (x - np.log1p(-np.exp(x))) - (y - np.log1p(-np.exp(y)))
    assert pref.orpo_loss(w[:1], l[:1], 2, 3).item() == pytest.approx(1 + 0.1 * np.logaddexp(0, -odds_gap))
    assert orpo >= 0.5
    (orpo + loss).backward()
    assert w.grad.isfinite().all() and l.grad.isfinite().all()
    assert w.grad[0] < 0 and l.grad[0] > 0


def test_binary_mask():
    lp = torch.tensor([[0.1, 0.2], [0.2, 0.3]], requires_grad=True)
    loss = pref.kto_loss(lp, [2, 2], [True, False], token_mask=[[1, 0], [0, 1]])
    loss.backward()
    assert lp.grad[0, 0] < 0 and lp.grad[1, 1] > 0
    assert lp.grad[1, 0] == lp.grad[0, 1] == 0
    assert torch.isfinite(pref.kto_loss(lp, [2, 2], [True, False]))


@pytest.mark.parametrize("algo", ["kto", "tkto"])
def test_singleton_feedback_uses_prior_scores(monkeypatch, tmp_path, algo):
    audio = tmp_path / "song.wav"
    audio.touch()
    record = pref.BinaryFeedbackRecord("pop", "", audio, True, token_mask=[1, 0])
    batches = pref._PreferenceBatches([record], [], None)
    section = AceMusicFlashConfig(lm_preference_algo=algo, kto_beta=1.0)
    model = LoRALinear(torch.nn.Linear(1, 1), rank=1, alpha=1)

    def logps(model, tokenizer, score, device):
        return score.expand(2) if model.adapters_enabled else torch.zeros(2)

    monkeypatch.setattr(pref, "_token_logps", logps)
    values, gradients = [], []
    for current in (1.0, 2.0, 3.0):
        score = torch.tensor(current, requires_grad=True)
        loss = batches.lm_loss(model, None, [(record, [score])], "cpu", section)
        loss.backward()
        values.append(loss.item())
        gradients.append(score.grad.item())
        assert not batches.kto_baseline.value.requires_grad
    assert 0.5 > values[0] > values[1] > values[2]
    assert gradients[0] < gradients[1] < gradients[2] < 0
    assert values[1] == pytest.approx(1 / (1 + np.exp(2 - 0.1)))


def test_binary_dataset_and_token_mask(tmp_path):
    sf.write(tmp_path / "song.wav", np.zeros(480), 48000)
    file = tmp_path / "feedback.jsonl"
    file.write_text(json.dumps(dict(prompt="pop", audio="song.wav", is_desirable=False, token_mask=[1, 0])))
    (row,) = pref.load_preference_dataset(file)
    assert isinstance(row, pref.BinaryFeedbackRecord)
    assert not row.is_desirable and row.token_mask == [1, 0] and row.audio == tmp_path / "song.wav"
    with pytest.raises(ConfigError):
        pref.kto_loss(torch.ones(1, 2), [2], [True], token_mask=[[1, -1]])


@pytest.mark.parametrize("prompt", ["", "  \t"])
def test_lm_feedback_requires_prompt_on_original_line(tmp_path, prompt):
    (tmp_path / "song.wav").touch()
    path = tmp_path / "feedback.jsonl"
    path.write_text("\n\n" + json.dumps(dict(prompt=prompt, audio="song.wav", is_desirable=True)))
    with pytest.raises(ConfigError, match="line 3.*prompt"):
        pref.load_preference_dataset(path)


@pytest.mark.parametrize("mask", [[1e-40], [1e-50], [1, 0]])
def test_tkto_mask_after_tokenization(tmp_path, monkeypatch, mask):
    (tmp_path / "song.wav").touch()
    path = tmp_path / "feedback.jsonl"
    path.write_text("\n\n" + json.dumps(dict(prompt="pop", audio="song.wav", is_desirable=True, token_mask=mask)))
    record, = pref.load_preference_dataset(path, human_pair_weight=1)
    batches = pref._PreferenceBatches([record], [], None)
    model = LoRALinear(torch.nn.Linear(1, 1), rank=1, alpha=1)
    score = torch.tensor([0.8], requires_grad=True)
    # Returning an existing leaf bypasses no_grad and exercises the explicit detach.
    reference = torch.zeros(1, requires_grad=True)
    monkeypatch.setattr(pref, "_token_logps", lambda m, *a: score if m.adapters_enabled else reference)
    section = AceMusicFlashConfig(lm_preference_algo="tkto", kto_beta=1)
    args = model, None, [(record, [None])], "cpu", section
    if len(mask) != 1:
        with pytest.raises(ConfigError, match="line 3.*token_mask"):
            batches.lm_loss(*args)
        return
    loss = batches.lm_loss(*args)
    loss.backward()
    assert reference.grad is None
    expected = 1 / (1 + np.exp(0.8))
    assert loss.item() == pytest.approx(expected)
    assert score.grad.item() == pytest.approx(-expected * (1 - expected))


@pytest.mark.parametrize("algo", ["kto", "tkto", "flow_grpo"])
def test_reference_and_policy_gradients_with_swap(monkeypatch, algo):
    from arrietty.training.block_swap import BlockSwapPlan, TransformerBlockSwap

    def run(swap):
        model = LoRALinear(torch.nn.Linear(2, 2, bias=False), rank=1, alpha=1)
        with torch.no_grad():
            model.weight.fill_(0.1)
            model.lora_A.fill_(0.5)
            model.lora_B.fill_(0.25)
        if swap:
            controller = TransformerBlockSwap([model], BlockSwapPlan(1, 0, (0,)), device="cpu")
        references = []

        def forward(x, *args):
            output = model(x)
            if not model.adapters_enabled:
                references.append(output)
            return output

        try:
            x = torch.ones(2, 2)
            if algo == "flow_grpo":
                # Equal rewards isolate the gradient of the reference KL penalty.
                scorer = SimpleNamespace(score=lambda clips, **kw: [SimpleNamespace(score=0) for _ in clips])
                loss = pref.flow_grpo_step(model, forward, x, lambda y: y.T, scorer, steps=2,
                                           group_size=2, generator=torch.Generator().manual_seed(7))
            else:
                monkeypatch.setattr(pref, "_token_logps", lambda *args: forward(x).sum(-1))
                record = pref.BinaryFeedbackRecord("pop", "", Path("song.wav"), True, token_mask=[1, 0])
                section = AceMusicFlashConfig(lm_preference_algo=algo)
                batches = pref._PreferenceBatches([], [], None)
                loss = batches.lm_loss(model, None, [(record, [None])], "cpu", section)
            assert references and all(not ref.requires_grad for ref in references)
            loss.backward()
            grads = model.lora_A.grad, model.lora_B.grad
            assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads)
            return loss.detach(), grads
        finally:
            if swap:
                controller.close()

    torch.testing.assert_close(run(True), run(False))


def test_flow_reference_anchor_and_spo():
    model = LoRALinear(torch.nn.Linear(2, 2), rank=1, alpha=1)
    x = torch.eye(2)
    with pref.adapters_disabled(model):
        ref = model(x)
    assert not ref.requires_grad and model.adapters_enabled
    pred = model(x)
    target = ref + 1
    args = pred, ref, target, pred, ref, target
    loss = pref.crpo_flow_dpo_loss(*args)
    assert loss.item() == pytest.approx(np.log(2) + 0.25)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters() if p.requires_grad)
    args = target, ref, target, ref, ref, target
    assert pref.spo_flow_loss(*args, t=0.5) < pref.spo_flow_loss(*args, t=0.0)
    with pytest.raises(ConfigError):
        pref.crpo_flow_dpo_loss(*args, sft_weight=0)


def test_group_rollout_and_clip(tmp_path):
    with pytest.raises(ConfigError, match="flow_grpo_max_seconds"):
        AceMusicFlashConfig.from_dict({"flow_grpo_max_seconds": 15.1}, base_dir=tmp_path)
    adv = pref.group_advantages(torch.arange(4).float())
    assert adv.mean().abs() < 1e-6 and adv.std(unbiased=False) == pytest.approx(1)
    assert pref.clipped_policy_loss(torch.tensor([2.0, -2.0]), torch.tensor([1.0, -1.0])).item() == pytest.approx(
        -0.2
    )
    torch.manual_seed(7)
    model = LoRALinear(torch.nn.Linear(2, 2), rank=1, alpha=1)
    calls = []
    scorer = CompositeRewardScorer(
        RewardConfig(("audiobox", "clap")),
        hooks={"clap": lambda x, p: x.mean(), "audiobox": lambda x: calls.append(1) or x.mean()},
    )
    loss = pref.flow_grpo_step(model, lambda x, t: model(x), torch.zeros(10, 2), lambda x: x.T, scorer, steps=3)
    loss.backward()
    assert len(calls) == 4
    assert any(
        p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
        for p in model.parameters()
        if p.requires_grad
    )


def test_studio_and_serialization(tmp_path):
    from arrietty.graph_catalog import _node_type_map

    definitions = _node_type_map(tmp_path)
    key = backend.PREFERENCE_RL_NODE_TYPE
    assert definitions[key]["backend"] == "acemusic_flash"
    port = next(p for p in definitions[backend.TRAINER_NODE_TYPE]["inputs"] if p["key"] == key)
    assert port["required"] is False and port["allowed_source_backends"] == ["acemusic_flash"]
    defaults = {k: v.default for k, v in PREFERENCE_FIELDS.items()}
    for path in sorted(FOLDER.glob("*")):
        cfg = (
            load_run_config(path)
            if path.suffix == ".yaml"
            else compile_graph_spec(json.loads(path.read_text()), project_root=tmp_path).config
        )
        if path.name == "workflow-preference-rl-simpo-crpo.json":
            assert cfg.acemusic_flash.preference_rl_enabled
            assert cfg.acemusic_flash.training_target == "both"
            assert cfg.acemusic_flash.preference_source == "reviews"
            continue
        before = cfg.to_dict()
        assert defaults.keys().isdisjoint(before["acemusic_flash"])
        cfg.acemusic_flash = AceMusicFlashConfig.from_dict(
            {**before["acemusic_flash"], **defaults}, base_dir=tmp_path
        )
        assert yaml.safe_dump(before, sort_keys=False) == yaml.safe_dump(cfg.to_dict(), sort_keys=False), path


@pytest.mark.parametrize("lm,dit", [("simpo", "crpo"), ("orpo", "spo"), ("kto", "flow_grpo")])
def test_joint_preference_training(joint_training, tmp_path, monkeypatch, lm, dit):
    from arrietty.training import acemusic_flash_losses as losses

    indices = []
    original = losses.sample_timestep

    def sample(section, device, index=0):
        indices.append(index)
        return original(section, device, index=index)

    monkeypatch.setattr(losses, "sample_timestep", sample)
    cfg = joint_training
    section = cfg.acemusic_flash
    section.lm_preference_algo = lm
    section.dit_preference_algo = dit
    section.dit_steps = 3
    if dit in ("crpo", "spo"):
        section.num_timestep_buckets = 2
        cfg.trainer.epochs = 2
    section.preference_rl_enabled = True
    section.preference_dataset_path = tmp_path / "pairs.jsonl"
    section.preference_dataset_path.write_text(
        json.dumps(
            dict(prompt="pop", lyrics="[Instrumental]", chosen_audio="song.wav", rejected_audio="other.wav")
        )
    )
    sf.write(tmp_path / "other.wav", np.linspace(0.1, -0.1, 1920 * 5), 48000)
    np.save(tmp_path / "other.npy", np.arange(5, -1, -1, dtype=np.int32))
    with cfg.dataset.manifest_csv.open("a") as out:
        out.write("pop,[Instrumental],other.wav,other.npy\n")
    metrics = []
    run = tmp_path / "train"
    flash.train_acemusic_flash(
        cfg,
        run_dir=run,
        log_event=lambda *a: None,
        update_metrics=lambda *a: metrics.append(a[2]),
        decoder=lambda x: x[:, :2].T.repeat_interleave(1920, dim=1) * 0.05,
    )
    bundle = run / "final_adapter"
    metadata = flash.validate_acemusic_flash_adapter(cfg, bundle)
    assert metadata["target"] == "both" and metadata["preference_rl_enabled"]
    assert (metadata["lm_preference_algo"], metadata["dit_preference_algo"]) == (lm, dit)
    if dit in ("crpo", "spo"):
        assert indices == [0, 1]
    if dit == "crpo":
        child = bundle / "dit_adapter"
        saved = flash.validate_acemusic_flash_adapter(cfg, child)
        assert saved["target"] == "dit"
        assert saved["preference_rl_enabled"] is True
        assert (saved["lm_preference_algo"], saved["dit_preference_algo"]) == (lm, dit)
        cfg.trainer.epochs = saved["epoch"] + 1
        for target, source in (("dit", child), ("both", bundle)):
            section.training_target = target
            cfg.trainer.resume_from = source
            resumed = tmp_path / target
            events = []
            flash.train_acemusic_flash(
                cfg, run_dir=resumed, log_event=lambda *a: events.append(a), update_metrics=lambda *a: None
            )
            assert any(a[1] == "resume" and a[3]["step"] == saved["step"] for a in events)
            output = resumed / "final_adapter"
            if target == "both":
                assert flash.load_acemusic_flash_adapter_metadata(output)["phases_done"] == ["dit", "lm"]
                output /= "dit_adapter"
            updated = flash.validate_acemusic_flash_adapter(cfg, output)
            flash._check_resume_objective(updated, cfg)
            assert updated["epoch"] == cfg.trainer.epochs and updated["step"] > saved["step"]
        # An interrupted joint run must reuse the completed DiT only on an objective match.
        (bundle / "metadata.json").write_text(json.dumps({**metadata, "phases_done": ["dit"]}))
        cfg.trainer.resume_from = bundle
        interrupted = tmp_path / "interrupted"
        resumed_phases = []
        flash.train_acemusic_flash(
            cfg, run_dir=interrupted, log_event=lambda *a: None,
            update_metrics=lambda *a: resumed_phases.append(a[2]["phase"]),
        )
        assert set(resumed_phases) == {"lm"}
        copied = interrupted / "final_adapter" / "dit_adapter"
        assert flash.load_acemusic_flash_adapter_metadata(copied) == saved
        path = child / "metadata.json"
        path.write_text(json.dumps({**saved, "dit_preference_algo": "flow_grpo"}))
        with pytest.raises(ConfigError, match="dit_preference_algo"):
            flash.train_acemusic_flash(
                cfg, run_dir=tmp_path / "resume", log_event=lambda *a: None, update_metrics=lambda *a: None
            )
    assert {m["phase"] for m in metrics if "loss" in m} == {"dit", "lm"}


def test_fractional_mask_rescaling():
    lp = torch.tensor([[0.8], [-0.8], [5.0]], requires_grad=True)

    def evaluate(scale):
        mask = torch.tensor([[0.25], [0.125], [0.0]]) * scale
        loss = pref.kto_loss(lp, None, [True, False, True], token_mask=mask, beta=1)
        return loss.detach(), torch.autograd.grad(loss, lp)[0]

    loss, grad = evaluate(1)
    assert loss.item() == pytest.approx(1 / (1 + np.exp(0.8)))
    assert grad[2].item() == 0
    torch.testing.assert_close(evaluate(16), (loss, grad))


@pytest.mark.parametrize("name", [
    "stereo_mrstft_weight", "ag_repa_weight", "dispersive_weight", "contrastive_fm_weight",
    "label_smoothing", "z_loss_weight", "dop_weight", "dit_continuation_prob", "min_snr_gamma",
])
def test_unused_auxiliary_losses_rejected(tmp_path, name):
    with pytest.raises(ConfigError, match=name):
        AceMusicFlashConfig.from_dict({"preference_rl_enabled": True, name: 0.1}, base_dir=tmp_path)


@pytest.mark.parametrize("field", ["preference_dataset_path", "reviews_dir"])
def test_explicit_feedback_rejected_before_dataset_prep(tmp_path, field):
    cfg = fixtures._config(tmp_path)
    section = cfg.acemusic_flash
    section.preference_rl_enabled = section.dataset_prep_enabled = True
    setattr(section, field, tmp_path / "feedback.jsonl")
    with pytest.raises(ConfigError, match=f"dataset_prep_enabled.*{field}"):
        flash.train_acemusic_flash(cfg, run_dir=tmp_path / "run", log_event=None, update_metrics=None)
    assert not (tmp_path / "run").exists()


def test_resume_objective(joint_training):
    cfg = joint_training
    section = cfg.acemusic_flash
    flash._check_resume_options({}, cfg)
    section.preference_rl_enabled = True
    with pytest.raises(ConfigError, match="preference_rl_enabled"):
        flash._check_resume_options({}, cfg)
    meta = flash._metadata(cfg, epoch=1, step=1, target_modules=[])
    flash._check_resume_options(meta, cfg)
    section.lm_preference_algo = "orpo"
    with pytest.raises(ConfigError, match="lm_preference_algo"):
        flash._check_resume_options(meta, cfg)
    section.dit_preference_algo = "flow_grpo"
    with pytest.raises(ConfigError, match="dit_preference_algo"):
        flash._check_resume_options({**meta, "target": "dit"}, cfg)


def test_grpo_after_preview_and_gaussian_kl(tmp_path, monkeypatch):
    cfg = SimpleNamespace(acemusic_flash=AceMusicFlashConfig(sample_every_n_steps=1),
                          trainer=SimpleNamespace(device="cpu"), eval=SimpleNamespace(seed=7))
    model = LoRALinear(torch.nn.Linear(2, 2), rank=1, alpha=1, dropout=0.5)
    model.train()
    model.dropout.eval()
    events = []

    def preview(model, output_path, **kwargs):
        assert not model.training
        output_path.touch()

    flash.sample_preview(cfg, tmp_path, 1, model, {"target": "dit"}, lambda *a: events.append(a[1]), preview)
    assert events == ["preview"] and model.training and not model.dropout.training
    ratios = []

    def capture(log_ratio, advantages, clip):
        ratios.append(log_ratio.detach())
        return log_ratio.mean()

    monkeypatch.setattr(pref, "clipped_policy_loss", capture)
    scorer = SimpleNamespace(score=lambda clips, **kw: [SimpleNamespace(score=0.0) for _ in clips])

    def velocity(x, t):
        return model.dropout(torch.ones_like(x)) * 2 if model.adapters_enabled else torch.zeros_like(x)

    loss = pref.flow_grpo_step(model, velocity, torch.zeros(3, 2), lambda x: x.T, scorer, steps=2, kl_weight=1)
    torch.testing.assert_close(ratios[0], torch.zeros(4))
    # t=1, dt=-1/2, six coordinates each shifted by one, unit transition variance.
    assert loss.item() == pytest.approx(3.0)


def test_transition_ratio_and_kl_against_normal(monkeypatch):
    model = LoRALinear(torch.nn.Linear(2, 2), rank=1, alpha=1)
    x = torch.tensor([[0.5, 1.0]])
    nxt = torch.tensor([[-0.1, 0.3]])
    t, dt = 0.5, -0.25

    def rollout(velocity, initial, **kwargs):
        velocity(x, t)
        velocity(nxt, t + dt)
        return nxt

    def velocity(value, time):
        if not model.adapters_enabled:
            return torch.zeros_like(value)
        return torch.full_like(value, 2 if torch.is_grad_enabled() else 1)

    def transition(speed):
        mean = x + dt * (x + (2 - t) * speed)
        return torch.distributions.Normal(mean, (-2 * t * dt) ** 0.5)

    predicted = transition(2)
    expected_ratio = (predicted.log_prob(nxt) - transition(1).log_prob(nxt)).sum()
    expected_kl = torch.distributions.kl_divergence(predicted, transition(0)).sum()
    monkeypatch.setattr(pref, "sample_dit_flow", rollout)
    monkeypatch.setattr(pref, "clipped_policy_loss", lambda ratios, adv, clip: ratios.mean())
    scorer = SimpleNamespace(score=lambda clips, **kw: [SimpleNamespace(score=0.0) for _ in clips])
    for weight in (0, 1):
        loss = pref.flow_grpo_step(model, velocity, x, lambda z: z.T, scorer, steps=2, kl_weight=weight)
        torch.testing.assert_close(loss, expected_ratio + weight * expected_kl)


@pytest.mark.parametrize("algo", ["kto", "tkto"])
def test_lm_running_baseline_resume(joint_training, tmp_path, monkeypatch, algo):
    cfg = joint_training
    section = cfg.acemusic_flash
    section.training_target = "lm"
    section.preference_rl_enabled = True
    section.lm_preference_algo = algo
    section.preference_dataset_path = tmp_path / "feedback.jsonl"
    section.preference_dataset_path.write_text(json.dumps(
        dict(prompt="pop", lyrics="[Instrumental]", audio="song.wav", is_desirable=True)
    ))
    previous = []
    observe = pref._KTOBaseline.observe

    def capture(self, scores, valid):
        previous.append(self.value)
        return observe(self, scores, valid)

    monkeypatch.setattr(pref._KTOBaseline, "observe", capture)

    def train(name):
        run = tmp_path / name
        flash.train_acemusic_flash(cfg, run_dir=run, log_event=lambda *a: None, update_metrics=lambda *a: None)
        return run / "final_adapter"

    root = train("first")
    for folder in (root, tmp_path / "first/checkpoints/step-000001"):
        state = torch.load(folder / "trainer_state.pt", weights_only=True, map_location="cpu")
        assert state["kto_baseline"].ndim == 0 and not state["kto_baseline"].requires_grad
    cfg.trainer.resume_from = root
    cfg.trainer.epochs = 2
    state["kto_baseline"] = torch.tensor(0.375)
    torch.save(state, root / "trainer_state.pt")
    train("second")
    assert previous[0] is None and previous[1].item() == 0.375
    del state["kto_baseline"]
    torch.save(state, root / "trainer_state.pt")
    train("legacy")
    assert previous[2] is None
