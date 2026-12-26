from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Any

from arrietty.config_base import ConfigError, _coerce_path
from arrietty.prompt_suites import PromptSuite


# These backends have a separate generation destination in addition to
# eval.audio_output. Inputs such as source WAVs and adapter paths are not
# included here.
BACKEND_OUTPUT_FIELDS: dict[str, dict[str, str]] = {
    "deepafx_st": {"output_path": ".wav"},
    "folkrnn": {"output_path": ".abc"},
    "midigpt": {"output_midi": ".mid"},
    "mulacover": {"output_audio": ".wav"},
    "tria": {"output_wav": ".wav"},
    "ultimate_drums": {"output_midi": ".mid"},
}
BACKEND_OUTPUT_GUARDS: dict[str, tuple[str, ...]] = {
    "mulacover": ("symbolic_save_dir",),
}


def backend_output_fields(backend: str) -> set[str]:
    return set(BACKEND_OUTPUT_FIELDS.get(backend, {})) | set(BACKEND_OUTPUT_GUARDS.get(backend, ()))


def run_relative_output(value: Any) -> Path | None:
    """Validate a portable relative destination without anchoring it to cwd."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if not isinstance(value, (str, Path)):
        raise ConfigError("run-relative audio_output must be a relative path")
    text = str(value).strip()
    path = Path(text)
    if (not text or "\x00" in text or "\\" in text or text.startswith(("/", "~"))
            or path.is_absolute() or PureWindowsPath(text).drive or ".." in path.parts):
        raise ConfigError("run-relative audio_output must not be absolute or escape the run")
    return path


@dataclass(slots=True)
class EvalConfig:
    adapter_path: Path | None = None
    ar_adapter_path: Path | None = None
    nar_adapter_path: Path | None = None
    checkpoint_step: int | None = None
    prompt_id: str = ""
    lyrics: str = ""
    style_prompt: str = ""
    reference_audio: Path | None = None
    duration_seconds: float = 30.0
    seed: int = 0
    steps: int = 16
    cfg_strength: float = 2.0
    candidate_count: int = 1
    compare_base: bool = False
    evaluate_saved_checkpoints: bool = False
    compare_base_once: bool = True
    seeds_per_prompt: int = 1
    prompt_suite: PromptSuite | None = None
    prompt_suite_base_dir: Path | None = None
    audio_output: Path | None = None
    # Missing policy in historical YAML means the old project-relative or
    # explicitly absolute destination, not a newly run-relative destination.
    output_policy: str = "legacy_explicit"
    search_mode: str = "none"
    search_candidates: int = 1
    search_total_nfe_budget: int = 0
    search_step_scale: float = 0.35
    search_proposal_mode: str = "variance_preserving"
    search_verifier_fallback: bool = True
    _output_bound: bool = field(default=False, repr=False, compare=False)
    _requested_audio_output: Path | None = field(default=None, repr=False, compare=False)

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None, *, base_dir: Path | None = None) -> "EvalConfig":
        data = payload or {}
        base_dir = base_dir.resolve() if base_dir is not None else Path.cwd()
        raw_step = data.get("checkpoint_step")
        checkpoint_step = int(raw_step) if raw_step is not None and str(raw_step).strip() != "" else None
        output_policy = str(data.get("output_policy") or "legacy_explicit").strip()
        if output_policy not in {"legacy_explicit", "run_relative"}:
            raise ConfigError(f"Unsupported eval.output_policy: {output_policy}")
        audio_output = (
            run_relative_output(data.get("audio_output"))
            if output_policy == "run_relative"
            else _coerce_path(data.get("audio_output"), base_dir=base_dir)
        )
        raw_suite = data.get("prompt_suite")
        prompt_suite = PromptSuite.from_dict(raw_suite) if raw_suite is not None else None
        raw_suite_base = data.get("prompt_suite_base_dir")
        if raw_suite_base is not None and not isinstance(raw_suite_base, (str, Path)):
            raise ConfigError("eval.prompt_suite_base_dir must be a path")
        if isinstance(raw_suite_base, str) and "\x00" in raw_suite_base:
            raise ConfigError("eval.prompt_suite_base_dir must not contain NUL")
        if prompt_suite is None and raw_suite_base not in (None, ""):
            raise ConfigError("eval.prompt_suite_base_dir requires eval.prompt_suite")
        prompt_suite_base_dir = None
        if prompt_suite is not None:
            prompt_suite_base_dir = _coerce_path(raw_suite_base, base_dir=base_dir) or base_dir
        return cls(
            adapter_path=_coerce_path(data.get("adapter_path"), base_dir=base_dir),
            ar_adapter_path=_coerce_path(data.get("ar_adapter_path"), base_dir=base_dir),
            nar_adapter_path=_coerce_path(data.get("nar_adapter_path"), base_dir=base_dir),
            checkpoint_step=checkpoint_step,
            prompt_id=str(data.get("prompt_id", "")),
            lyrics=str(data.get("lyrics", "")),
            style_prompt=str(data.get("style_prompt", "")),
            reference_audio=_coerce_path(data.get("reference_audio"), base_dir=base_dir),
            duration_seconds=float(data.get("duration_seconds", 30.0)),
            seed=int(data.get("seed", 0)),
            steps=int(data.get("steps", 16)),
            cfg_strength=float(data.get("cfg_strength", 2.0)),
            candidate_count=int(data.get("candidate_count", 1)),
            compare_base=bool(data.get("compare_base", False)),
            evaluate_saved_checkpoints=bool(data.get("evaluate_saved_checkpoints", False)),
            compare_base_once=bool(data.get("compare_base_once", True)),
            seeds_per_prompt=int(data.get("seeds_per_prompt", 1)),
            prompt_suite=prompt_suite,
            prompt_suite_base_dir=prompt_suite_base_dir,
            audio_output=audio_output,
            output_policy=output_policy,
            search_mode=(
                data["search_mode"].strip()
                if "search_mode" in data and isinstance(data["search_mode"], str) and data["search_mode"].strip()
                else ("none" if data.get("search_mode") is None else (_ for _ in ()).throw(ConfigError("eval.search_mode must be a non-empty string")))
            ),
            search_candidates=(
                data.get("search_candidates", 1)
                if not isinstance(data.get("search_candidates", 1), bool) and isinstance(data.get("search_candidates", 1), int)
                else (_ for _ in ()).throw(ConfigError("eval.search_candidates must be an integer"))
            ),
            search_total_nfe_budget=(
                data.get("search_total_nfe_budget", 0)
                if not isinstance(data.get("search_total_nfe_budget", 0), bool) and isinstance(data.get("search_total_nfe_budget", 0), int)
                else (_ for _ in ()).throw(ConfigError("eval.search_total_nfe_budget must be an integer"))
            ),
            search_step_scale=_parse_search_step_scale(data.get("search_step_scale", 0.35)),
            search_proposal_mode=(
                data["search_proposal_mode"].strip()
                if "search_proposal_mode" in data and isinstance(data["search_proposal_mode"], str) and data["search_proposal_mode"].strip()
                else ("variance_preserving" if data.get("search_proposal_mode") is None else (_ for _ in ()).throw(ConfigError("eval.search_proposal_mode must be a non-empty string")))
            ),
            search_verifier_fallback=(
                data.get("search_verifier_fallback", True)
                if type(data.get("search_verifier_fallback", True)) is bool
                else (_ for _ in ()).throw(ConfigError("eval.search_verifier_fallback must be a boolean"))
            ),
        )


def _parse_search_step_scale(raw_value: Any) -> float:
    if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
        raise ConfigError("eval.search_step_scale must be numeric")
    try:
        value = float(raw_value)
    except OverflowError as exc:
        raise ConfigError("eval.search_step_scale overflowed float range") from exc
    if not (0.0 < value <= 1.0):
        raise ConfigError("eval.search_step_scale must be in (0.0, 1.0]")
    return value
