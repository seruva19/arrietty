import json

import torch
from starlette.testclient import TestClient

import test_review_pairs as reviews
from arrietty.training import preference_io as records
from arrietty.training import preference_losses as losses
from arrietty.training.review_store import ReviewStore

paired_environment = reviews.paired_environment


def test_revealed_review_jsonl_roundtrip(paired_environment, tmp_path):
    app, refs, paths, _, _ = paired_environment
    with TestClient(app(), base_url="http://127.0.0.1") as client:
        assignment = reviews._create(client, [refs["a"], refs["b"]]).json()
        key = assignment["assignment_id"]
        route = f"/api/reviews/blind/{key}/"
        choice = assignment["labels"][0]["label"]
        assert client.post(route + "decision", json=dict(label=choice, expected_version=1)).status_code == 200
        assert client.post(route + "reveal", json=dict(expected_version=2)).status_code == 200
        result = client.post("/api/reviews/export-preference", json=dict(assignment_id=key, expected_version=3))
        assert result.status_code == 200
    output = tmp_path / "pairs.jsonl"
    assert result.text == records.export_review_decisions_to_preference_jsonl(ReviewStore(tmp_path), output)
    pair, = records.load_preference_dataset(output)
    assert isinstance(pair, records.PreferencePair)
    assert {pair.chosen_audio, pair.rejected_audio} == {paths["a"], paths["b"]}
    assert [pair] == records.load_preference_dataset(reviews_dir=tmp_path)
    binary = tmp_path / "feedback.jsonl"
    binary.write_text(json.dumps(dict(prompt="same", audio=str(paths["a"]), is_desirable=True)))
    record, = records.load_preference_dataset(binary)
    assert isinstance(record, records.BinaryFeedbackRecord) and record.is_desirable


def test_token_objectives_favor_preferred_tokens():
    win = torch.tensor([[-0.2, -0.4]], requires_grad=True)
    lose = torch.tensor([[-1., -2.]], requires_grad=True)
    for loss in (losses.simpo_loss(win, lose, [2], [2]), losses.orpo_loss(win, lose, [2], [2]),
                 losses.kto_loss(torch.cat([win, lose]), [2, 2], [True, False])):
        gw, gl = torch.autograd.grad(loss, (win, lose))
        assert loss.isfinite() and (gw < 0).all() and (gl > 0).all()


def test_flow_and_clipped_objectives():
    v = torch.zeros(1, 2, 3, requires_grad=True)
    target = torch.ones_like(v)
    args = (v, v.detach(), target, v, v.detach(), -target)
    crpo = losses.crpo_flow_dpo_loss(*args, beta=2)
    spo = losses.spo_flow_loss(*args, beta=2, t=0.5)
    torch.testing.assert_close(spo, crpo)
    (spo + crpo).backward()
    assert (v.grad < 0).all()
    advantages = losses.group_advantages(torch.tensor([0., 2.]))
    assert advantages.tolist() == [-1, 1]
    clipped = losses.clipped_policy_loss(torch.tensor([-2., 2.]), advantages)
    torch.testing.assert_close(clipped, torch.tensor(-0.2))
