from __future__ import annotations

from pathlib import Path

from arrietty.config import RunConfig
from arrietty.provenance import build_provenance


ROOT = Path(__file__).resolve().parent.parent


def test_notices_state_the_shao_no_license_facts() -> None:
    text = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    assert "Shao: user-provisioned source without an upstream license" in text
    assert "publishes no repository-level source-code license" in text
    assert "All rights remain with the Shao authors" in text
    assert "release artifacts exclude the Shao source snapshot" in text
    assert "obtain permission from the upstream authors" in text
    assert "CC-BY-NC-4.0" in text
    assert "not legal advice" in text


def test_notices_are_reachable_from_the_readme_and_the_shao_backend_page() -> None:
    notices = ROOT / "THIRD_PARTY_NOTICES.md"
    assert notices.is_file()
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "[third-party notices](THIRD_PARTY_NOTICES.md)" in readme
    shao_path = ROOT / "docs" / "backends" / "shao" / "README.md"
    shao = shao_path.read_text(encoding="utf-8")
    notice_link = "../../../THIRD_PARTY_NOTICES.md"
    assert f"[third-party notices]({notice_link})" in shao
    assert (shao_path.parent / notice_link).resolve() == notices.resolve()
    assert "upstream source has no published repository-level license" in shao
    assert "all rights remain with the Shao authors, and Arrietty does not redistribute that source" in shao


def test_generation_provenance_records_resolved_recipe_and_adapter_hash(tmp_path: Path) -> None:
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    (adapter / "adapter.safetensors").write_bytes(b"weights")
    config = RunConfig.from_dict({
        "project_name": "arrietty-test",
        "output_dir": str(tmp_path / "runs"),
        "run_mode": "generate",
        "trainer": {
            "backend": "musicgen",
            "model_variant": "facebook/musicgen-small",
            "checkpoints_dir": str(tmp_path / "models"),
            "device": "cuda",
            "precision": "bf16",
        },
        "eval": {
            "adapter_path": str(adapter),
            "style_prompt": "warm analog ambient",
            "lyrics": "[Instrumental]",
            "seed": 73,
            "candidate_count": 4,
            "duration_seconds": 12,
        },
    })

    provenance = build_provenance(config)

    generation = provenance["generation"]
    assert generation["recipe"]["style_prompt"] == "warm analog ambient"
    assert generation["recipe"]["seed"] == 73
    assert generation["recipe"]["candidate_count"] == 4
    assert generation["adapter"]["path"] == str(adapter)
    assert len(generation["adapter"]["sha256"]) == 64
    assert generation["runtime"] == {"device": "cuda", "precision": "bf16"}
