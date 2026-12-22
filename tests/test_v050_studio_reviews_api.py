from __future__ import annotations

import io
import json

import numpy as np
import soundfile as sf
from starlette.testclient import TestClient

from arrietty.training import audio_metrics, preference_io
from tests.test_review_pairs import paired_environment  # noqa: F401


def _write_stereo_wav(path, freqs: tuple[float, ...], amp: float = 0.08, sr: int = 48000, seconds: float = 1.2):
    t = np.arange(int(round(seconds * sr)), dtype=np.float32) / sr
    wave = sum(np.sin(2.0 * np.pi * f * t) for f in freqs) * amp
    stereo = np.stack((wave, wave), axis=-1).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), stereo, sr, format="WAV", subtype="PCM_16")


def test_lufs_content_audible_delta_and_tinder_feedback_routes(paired_environment, tmp_path):  # noqa: F811
    app, refs, paths, *_ = paired_environment
    sr = 48000
    _write_stereo_wav(paths["a"], (120.0, 600.0, 6000.0), amp=0.05, sr=sr)
    # Genuine high-band spectral difference (> 1.5 dB after LUFS match)
    t = np.arange(int(round(1.2 * sr)), dtype=np.float32) / sr
    low_mid = (np.sin(2 * np.pi * 120.0 * t) + np.sin(2 * np.pi * 600.0 * t)) * 0.05
    high = np.sin(2 * np.pi * 7500.0 * t) * 0.25
    sf.write(str(paths["b"]), np.stack((low_mid + high, low_mid + high), axis=-1).astype(np.float32), sr, format="WAV", subtype="PCM_16")

    with TestClient(app(), base_url="http://127.0.0.1") as client:
        created = client.post("/api/reviews/paired", json={"candidates": [refs["a"], refs["b"]]})
        assert created.status_code == 200, created.text
        pair = created.json()
        aid = pair["assignment_id"]
        label_0 = pair["labels"][0]["label"]

        # 1) LUFS-matched blind content returns -18 LUFS WAV without leaking provenance.
        lufs_res = client.get(f"/api/reviews/blind/{aid}/content/{label_0}?lufs=1")
        assert lufs_res.status_code == 200, lufs_res.text
        assert lufs_res.headers.get("x-arrietty-lufs-matched") == "-18.0"
        data, read_sr = sf.read(io.BytesIO(lufs_res.content), always_2d=True, dtype="float32")
        assert abs(audio_metrics.measure_lufs(data.T, sample_rate=int(read_sr)) + 18.0) <= 0.6

        # 2) Audible Delta passes for genuine spectral change and never leaks candidate paths.
        delta_res = client.get(f"/api/reviews/blind/{aid}/audible-delta")
        assert delta_res.status_code == 200, delta_res.text
        delta_json = delta_res.json()
        assert delta_json["audible_pass"] is True
        assert delta_json["below_audible_threshold"] is False
        assert delta_json["max_abs_band_delta_db"] >= 1.5
        assert str(paths["a"]) not in delta_res.text
        assert str(paths["b"]) not in delta_res.text

        # 3) 1-click Tinder RL feedback saves record & queues 15-step Anti-Artifact Slider.
        fb_res = client.post(
            "/api/reviews/tinder-feedback",
            json={
                "assignment_id": aid,
                "choice_label": label_0,
                "defect_tags": ["metallic_vocal", "overcompressed"],
                "action": "anti_artifact_slider",
                "steps": 15,
            },
        )
        assert fb_res.status_code == 200, fb_res.text
        fb_json = fb_res.json()
        assert fb_json["saved"] is True
        assert fb_json["defect_tags"] == ["metallic_vocal", "overcompressed"]
        plan = fb_json["online_training_plan"]
        assert plan["status"] == "planned"
        assert plan["method"] == "anti_artifact_slider"
        assert plan["steps"] == 15
        assert len(plan["negative_prompts"]) == 2
        assert "preferences_path" not in plan  # unrevealed assignment must not leak filesystem paths

        # Invalid defect tag rejected with 400.
        bad_fb = client.post(
            "/api/reviews/tinder-feedback",
            json={"assignment_id": aid, "choice_label": label_0, "defect_tags": ["nonexistent_tag"]},
        )
        assert bad_fb.status_code == 400

        # Generic unpaired blind assignment must be rejected with 400.
        unpaired = client.post("/api/reviews/blind", json={"candidates": [refs["a"], refs["b"]]}).json()
        unpaired_fb = client.post(
            "/api/reviews/tinder-feedback",
            json={"assignment_id": unpaired["assignment_id"], "choice_label": unpaired["labels"][0]["label"]},
        )
        assert unpaired_fb.status_code == 400

    # Verify JSONL written under project .arrietty/tinder_preferences.jsonl is loadable by preference_io.
    pref_file = tmp_path / ".arrietty" / "tinder_preferences.jsonl"
    assert pref_file.is_file()
    raw_line = json.loads(pref_file.read_text(encoding="utf-8").strip().splitlines()[-1])
    assert raw_line["metadata"]["defect_tags"] == ["metallic_vocal", "overcompressed"]
    records = preference_io.load_preference_dataset(pref_file, project_root=tmp_path)
    assert len(records) == 1
    assert {records[0].chosen_audio, records[0].rejected_audio} == {paths["a"].resolve(), paths["b"].resolve()}


def test_audible_delta_flags_gain_only_difference_below_threshold(paired_environment):  # noqa: F811
    app, refs, paths, *_ = paired_environment
    _write_stereo_wav(paths["a"], (120.0, 600.0, 6000.0), amp=0.05)
    # Loudness-only gain (+9 dB) -> must fail audible delta gate after LUFS matching.
    _write_stereo_wav(paths["b"], (120.0, 600.0, 6000.0), amp=0.05 * (10.0 ** (9.0 / 20.0)))

    with TestClient(app(), base_url="http://127.0.0.1") as client:
        pair = client.post("/api/reviews/paired", json={"candidates": [refs["a"], refs["b"]]}).json()
        delta_res = client.get(f"/api/reviews/blind/{pair['assignment_id']}/audible-delta")
        assert delta_res.status_code == 200, delta_res.text
        delta = delta_res.json()
        assert delta["audible_pass"] is False
        assert delta["below_audible_threshold"] is True
        assert delta["warning"] == "below_audible_threshold"


def test_tinder_feedback_resolves_prompt_and_lyrics_from_resolved_yaml(paired_environment, tmp_path):  # noqa: F811
    app, refs, paths, *_ = paired_environment
    _write_stereo_wav(paths["a"], (220.0, 440.0), amp=0.08)
    _write_stereo_wav(paths["b"], (220.0, 660.0), amp=0.08)
    # Write config.resolved.yaml into run directories matching the fixture prompt_id ('same').
    for key in ("a", "b"):
        run_root = tmp_path / "output" / refs[key]["run_id"]
        (run_root / "config.resolved.yaml").write_text(
            "eval:\n  prompt_suite:\n    cases:\n"
            "      - id: same\n"
            '        style_prompt: "warm analog synthwave"\n'
            '        lyrics: "[Verse]\\nNeon skyline"\n',
            encoding="utf-8",
        )
    with TestClient(app(), base_url="http://127.0.0.1") as client:
        pair = client.post("/api/reviews/paired", json={"candidates": [refs["a"], refs["b"]]}).json()
        res = client.post(
            "/api/reviews/tinder-feedback",
            json={
                "assignment_id": pair["assignment_id"],
                "choice_label": pair["labels"][0]["label"],
                "defect_tags": [],
                "action": "online_flow_dpo",
                "steps": 15,
            },
        )
        assert res.status_code == 200, res.text
        assert res.json()["online_training_plan"]["status"] == "planned"
    pref_file = tmp_path / ".arrietty" / "tinder_preferences.jsonl"
    rec = json.loads(pref_file.read_text(encoding="utf-8").strip().splitlines()[-1])
    assert rec["prompt"] == "warm analog synthwave"
    assert rec["lyrics"] == "[Verse]\nNeon skyline"
