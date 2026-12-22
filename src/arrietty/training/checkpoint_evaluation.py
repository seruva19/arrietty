from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path
from typing import Callable

from arrietty.config import RunConfig
from arrietty.training.artifact_index import build_artifact_index
from arrietty.training.post_train_sample import build_post_train_sample_config
from arrietty.training.runtime_io import emit_run_event
from arrietty.training.runtime_state import ManagedRun


Generate = Callable[[ManagedRun, RunConfig], None]
_NUMBERED = re.compile(r"(epoch|step|checkpoint)[-_ =]?(\d+)", re.IGNORECASE)


def _evaluation_metadata(config: RunConfig) -> dict:
    if config.reward_scorer is None:
        return {}
    from arrietty.training.rewards import eval_independence, reward_lyrics

    return {"eval_independence": eval_independence(config.reward_scorer, lyrics=reward_lyrics(config))}


def evaluate_saved_checkpoints(
    managed: ManagedRun,
    config: RunConfig,
    generate: Generate,
) -> bool:
    """Render one labelled LoRA track per saved checkpoint and an optional base reference."""
    if not config.eval.evaluate_saved_checkpoints:
        return False
    checkpoints = _saved_checkpoint_paths(managed.record.output_dir)
    checkpoints = _sample_cadence_checkpoints(checkpoints, config.trainer.sample_every_n_epochs)
    if not checkpoints:
        emit_run_event(
            managed, level="warning", kind="checkpoint_sample",
            message="No saved checkpoint matches the sample cadence; rendering the final adapter instead.",
        )
        return False
    if config.eval.prompt_suite is not None:
        from arrietty.training.evaluation_grid_runtime import execute_checkpoint_grid

        execute_checkpoint_grid(managed, config, checkpoints, generate)
        return True
    sample_root = managed.record.sample_dir / "checkpoints"
    base_rendered_seeds: set[int] = set()
    for index, checkpoint in enumerate(checkpoints, start=1):
        if managed.stop_event.is_set():
            break
        label = _checkpoint_label(checkpoint, index)
        for seed_index in range(config.eval.seeds_per_prompt):
            seed = config.eval.seed + seed_index
            output = sample_root / label
            if config.eval.seeds_per_prompt > 1:
                output /= f"seed-{seed}"
            sample_config = build_post_train_sample_config(
                config, managed.record.output_dir, output, adapter_path=checkpoint,
            )
            compare_base = config.eval.compare_base and (
                not config.eval.compare_base_once or seed not in base_rendered_seeds
            )
            sample_config = replace(
                sample_config,
                eval=replace(
                    sample_config.eval,
                    checkpoint_step=_checkpoint_number(checkpoint),
                    seed=seed,
                    compare_base=compare_base,
                    audio_output=output,
                    evaluate_saved_checkpoints=False,
                ),
            )
            emit_run_event(
                managed,
                level="info",
                kind="checkpoint_sample",
                message=f"Rendering checkpoint {index}/{len(checkpoints)}, seed {seed}: {label}.",
                payload={"checkpoint": str(checkpoint), "label": label, "seed": seed,
                         "compare_base": compare_base, **_evaluation_metadata(config)},
            )
            generate(managed, sample_config)
            if compare_base:
                base_rendered_seeds.add(seed)
    return True


def _saved_checkpoint_paths(run_dir: Path) -> list[Path]:
    indexed = build_artifact_index(run_dir).get("artifacts", [])
    candidates: dict[str, Path] = {}
    for artifact in indexed:
        if artifact.get("kind") not in {"checkpoint", "adapter"}:
            continue
        path = Path(str(artifact.get("path") or ""))
        if not path.exists() or _checkpoint_number(path) is None:
            continue
        root = _numbered_root(path, run_dir)
        candidates[str(root.resolve())] = root
    return sorted(candidates.values(), key=lambda path: (_checkpoint_number(path) or 0, path.as_posix()))


def _sample_cadence_checkpoints(checkpoints: list[Path], cadence: int) -> list[Path]:
    if cadence <= 1:
        return checkpoints
    selected = []
    for checkpoint in checkpoints:
        epoch_matches = list(re.finditer(r"epoch[-_ =]?(\d+)", checkpoint.as_posix(), re.IGNORECASE))
        if not epoch_matches or int(epoch_matches[-1].group(1)) % cadence == 0:
            selected.append(checkpoint)
    return selected


def _numbered_root(path: Path, run_dir: Path) -> Path:
    for candidate in (path, *path.parents):
        if candidate == run_dir.parent:
            break
        if _NUMBERED.fullmatch(candidate.name):
            return candidate
    return path


def _checkpoint_number(path: Path) -> int | None:
    matches = list(_NUMBERED.finditer(path.as_posix()))
    if not matches:
        return None
    match = next((item for item in reversed(matches) if item.group(1).lower() == "step"), matches[-1])
    return int(match.group(2))


def _checkpoint_label(path: Path, fallback: int) -> str:
    matches = list(_NUMBERED.finditer(path.as_posix()))
    if matches:
        match = next((item for item in reversed(matches) if item.group(1).lower() == "step"), matches[-1])
        return f"{match.group(1).lower()}-{int(match.group(2)):04d}"
    return f"checkpoint-{fallback:04d}"
