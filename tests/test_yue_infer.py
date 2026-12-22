from pathlib import Path

from arrietty.config import RunConfig
from arrietty.training.yue_infer import _portable_vendor_source
from arrietty.yue_runner import build_yue_generate_commands


def test_portable_vendor_source_disables_required_flash_attention() -> None:
    source = '\n'.join(
        [
            'attn_implementation="flash_attention_2"',
            'attn_implementation="flash_attention_2"',
            "model = torch.compile(model)",
            "model_stage2 = torch.compile(model_stage2)",
            "        prompt_ids = stage2_output",
            "    model.cpu()",
            "    del model",
            "    torch.cuda.empty_cache()",
            "print('Stage 2 DONE.\\n')",
            "run_n_segments = min(args.run_n_segments+1, len(lyrics))",
            "output_duration = prompt.shape[-1] // 50 // 6 * 6",
            "if output_duration*50 != prompt.shape[-1]:",
        ]
    )

    result = _portable_vendor_source(source)
    assert result.count('attn_implementation="sdpa"') == 2
    assert "model = torch.compile(model)" not in result
    assert "model_stage2 = torch.compile(model_stage2)" not in result
    assert "prompt_ids = stage2_output\n        del stage2_output\n        torch.cuda.empty_cache()" in result
    assert "del model\n    import gc\n    gc.collect()" in result
    assert "del model_stage2\nimport gc\ngc.collect()\ntorch.cuda.empty_cache()" in result
    assert "min(args.run_n_segments + 1, len(prompt_texts))" in result
    assert "output_duration = max(6, prompt.shape[-1] // 50 // 6 * 6)" in result
    assert "if output_duration * 50 < prompt.shape[-1]:" in result


def test_yue_generation_uses_neutral_runtime_entry(tmp_path: Path) -> None:
    config = RunConfig(project_name="yue_infer_test", output_dir=tmp_path / "runs")
    config.trainer.backend = "yue"
    config.trainer.vendor_repo = tmp_path / "vendor" / "YuE"
    config.trainer.checkpoints_dir = tmp_path / "checkpoints" / "yue"
    config.trainer.model_variant = "en_cot"
    config.eval.adapter_path = tmp_path / "adapter"
    config.eval.lyrics = "[verse]\nA bright pulse"

    command = build_yue_generate_commands(config, run_dir=tmp_path / "run")[0]

    assert Path(command[1]).name == "runtime_entry.py"
    assert command[2] == "yue-infer"
