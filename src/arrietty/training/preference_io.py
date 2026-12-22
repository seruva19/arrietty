"""Studio preference records and audio paths, usable without training dependencies."""

from __future__ import annotations

import json
from itertools import combinations
import math
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import yaml

from arrietty.config_base import ConfigError


TINDER_DEFECT_TAGS: tuple[str, ...] = (
    "metallic_vocal",
    "rhythm_drift",
    "overcompressed",
    "too_quiet",
)

DEFECT_NEGATIVE_PROMPTS: dict[str, str] = {
    "metallic_vocal": "metallic vocal artifacts, robotic vocoder sheen, harsh sibilance",
    "rhythm_drift": "unstable tempo, off-beat drums, rhythmic drift, sloppy groove",
    "overcompressed": "brickwall limiting, pumping overcompression, squashed dynamics, harsh clipping",
    "too_quiet": "weak thin dynamics, muffled quiet mix, recessed presence",
}


def validate_tinder_defect_tags(tags: list[str] | tuple[str, ...] | None) -> list[str]:
    if tags is None:
        return []
    if not isinstance(tags, (list, tuple)):
        raise ConfigError("defect_tags must be a list of known defect tags")
    seen: list[str] = []
    allowed = set(TINDER_DEFECT_TAGS)
    for raw in tags:
        if not isinstance(raw, str) or raw not in allowed:
            raise ConfigError(f"Unknown defect tag: {raw!r}. Expected subset of {sorted(allowed)}")
        if raw not in seen:
            seen.append(raw)
    return seen


def _validate_safe_feedback_target(target: Path, project_root: Path | None) -> Path:
    import os
    import stat

    resolved_root = Path(project_root).resolve() if project_root is not None else None
    if resolved_root is not None:
        try:
            rel_parts = target.relative_to(Path(project_root)).parts
        except ValueError:
            rel_parts = ()
        if rel_parts:
            probe = Path(project_root)
            for part in rel_parts[:-1]:
                probe = probe / part
                if probe.is_symlink():
                    raise ConfigError("Tinder feedback directory must not be a symlink")
        elif target.parent.is_symlink():
            raise ConfigError("Tinder feedback directory must not be a symlink")
    elif target.parent.is_symlink():
        raise ConfigError("Tinder feedback directory must not be a symlink")

    target.parent.mkdir(parents=True, exist_ok=True)
    resolved_parent = target.parent.resolve()
    if resolved_root is not None and not resolved_parent.is_relative_to(resolved_root):
        raise ConfigError("Tinder feedback destination must stay inside the project root")
    if target.is_symlink():
        raise ConfigError("Tinder feedback destination must not be a symlink")
    try:
        lst = os.lstat(target)
    except FileNotFoundError:
        lst = None
    if lst is not None:
        if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
            raise ConfigError("Tinder feedback destination must be a regular file")
        reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        if reparse_flag and (getattr(lst, "st_file_attributes", 0) & reparse_flag):
            raise ConfigError("Tinder feedback destination must not be a reparse point or symlink")
        if resolved_root is not None and not target.resolve().is_relative_to(resolved_root):
            raise ConfigError("Tinder feedback destination must stay inside the project root")
    return target


def append_tinder_feedback_record(
    store_path: Path,
    *,
    assignment_id: str,
    choice_label: str,
    rejected_label: str | None = None,
    defect_tags: list[str] | tuple[str, ...] | None = None,
    chosen_audio: str | Path | None = None,
    rejected_audio: str | Path | None = None,
    prompt: str = "",
    lyrics: str = "",
    weight: float = 1.0,
    metadata: dict | None = None,
    project_root: Path | None = None,
) -> dict:
    """Append a 1-click Tinder A/B + defect-tag feedback record to JSONL."""
    import os
    import stat

    clean_tags = validate_tinder_defect_tags(defect_tags)
    eff_weight = _number(weight, "weight")
    if eff_weight <= 0:
        raise ConfigError("Preference weight must be positive")
    if not isinstance(assignment_id, str) or not assignment_id.strip():
        raise ConfigError("assignment_id is required")
    if not isinstance(choice_label, str) or not choice_label.strip():
        raise ConfigError("choice_label is required")

    meta = dict(metadata or {})
    meta.update({
        "channel": "tinder_rl",
        "assignment_id": assignment_id,
        "choice_label": choice_label,
        "rejected_label": rejected_label,
        "defect_tags": clean_tags,
    })
    record: dict = {
        "prompt": str(prompt or ""),
        "lyrics": str(lyrics or ""),
        "weight": eff_weight,
        "source": "reviews",
        "metadata": meta,
    }
    if chosen_audio is not None and rejected_audio is not None:
        record["chosen_audio"] = str(chosen_audio)
        record["rejected_audio"] = str(rejected_audio)

    target = _validate_safe_feedback_target(Path(store_path), project_root)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(os.fspath(target), flags, 0o644)
    except OSError as exc:
        raise ConfigError(f"Refusing unsafe Tinder feedback destination: {exc}") from exc
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise ConfigError("Tinder feedback destination must be a regular file")
        with os.fdopen(fd, "a", encoding="utf-8") as handle:
            fd = -1
            handle.write(line)
    finally:
        if fd >= 0:
            os.close(fd)
    return record


def build_online_feedback_plan(
    store_path: Path,
    *,
    action: str,
    defect_tags: list[str] | tuple[str, ...] | None = None,
    steps: int = 15,
) -> dict:
    """Build a bounded 15-step Online Flow-DPO or Anti-Artifact Slider plan from Tinder feedback."""
    if action not in ("online_flow_dpo", "anti_artifact_slider"):
        raise ConfigError(f"Unsupported online feedback action: {action!r}")
    if type(steps) is not int or not 5 <= steps <= 200:
        raise ConfigError("Online feedback steps must be an integer in [5, 200]")
    clean_tags = validate_tinder_defect_tags(defect_tags)
    negative_prompts = [DEFECT_NEGATIVE_PROMPTS[tag] for tag in clean_tags]
    return {
        "status": "planned",
        "method": action,
        "steps": steps,
        "preferences_path": str(Path(store_path)),
        "defect_tags": clean_tags,
        "negative_prompts": negative_prompts,
        "slider_config": (
            {
                "steps": steps,
                "target_scale": -1.5,
                "optimizer_type": "prodigy",
                "use_rslora": True,
                "latent_source": "base_rollout",
            }
            if action == "anti_artifact_slider"
            else None
        ),
        "dpo_config": (
            {
                "steps": steps,
                "method": "flow_dpo",
                "beta": 0.1,
                "preference_source": "reviews",
            }
            if action == "online_flow_dpo"
            else None
        ),
    }


@dataclass(frozen=True)
class PreferencePair:
    prompt: str
    lyrics: str
    chosen_audio: Path
    rejected_audio: Path
    chosen_score: float | None = None
    rejected_score: float | None = None
    weight: float = 1.0
    token_mask: list[float] | None = None
    source: str = "reviews"
    metadata: dict = field(default_factory=dict)
    source_location: str | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class BinaryFeedbackRecord:
    prompt: str
    lyrics: str
    audio: Path
    is_desirable: bool
    weight: float = 1.0
    token_mask: list[float] | None = None
    source: str = "reviews"
    metadata: dict = field(default_factory=dict)
    source_location: str | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class _JsonLine:
    data: dict
    location: str


@contextmanager
def _record_errors(location):
    try:
        yield
    except (ValueError, TypeError, KeyError, OverflowError, OSError) as exc:
        raise ConfigError(f"Invalid record in {location}: {exc}") from exc


def _number(value, name):
    # Bound integers before float conversion, and keep products in float32 range.
    if type(value) not in (int, float) or abs(value) > 1e6 or not math.isfinite(value):
        raise ConfigError(f"{name} must be finite and at most 1000000 in magnitude")
    return float(value)


def _validate_fields(row, *, require_prompt=False):
    if not isinstance(row.get("prompt"), str) or not isinstance(row.get("lyrics", ""), str):
        raise ConfigError("Expected text prompt and lyrics")
    if require_prompt and not row["prompt"].strip():
        raise ConfigError("LM requires a non-empty prompt")
    if not isinstance(row.get("metadata", {}), dict):
        raise ConfigError("Expected a metadata object")
    if _number(row.get("weight", 1), "weight") <= 0:
        raise ConfigError("Preference weight must be positive")
    for key in ("chosen_score", "rejected_score"):
        if row.get(key) is not None:
            _number(row[key], key)
    mask = row.get("token_mask")
    if mask is not None and (
        not isinstance(mask, list) or not mask
        or any(_number(value, "token_mask") < 0 for value in mask) or not any(mask)
    ):
        raise ConfigError("token_mask must contain nonnegative numbers and at least one positive weight")


def _records(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        for i, line in enumerate(stream, 1):
            if line.strip():
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError
                    yield _JsonLine(row, f"{path} line {i}")
                except ValueError as exc:
                    raise ConfigError(f"Invalid record in {path} line {i}") from exc


def media_path(value, root, trusted_roots=(), *, trusted_absolute=False):
    """Relative paths stay in their dataset even when other absolute roots are trusted."""
    if not isinstance(value, (str, Path)):
        raise ConfigError("Expected preference audio path")
    path = Path(value)
    root = Path(root).resolve()
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root):
        if not path.is_absolute() or not (
            trusted_absolute or any(resolved.is_relative_to(Path(r).resolve()) for r in trusted_roots)
        ):
            raise ConfigError("Preference audio outside permitted roots")
    if not resolved.is_file():
        raise ConfigError(f"Missing preference audio {resolved}")
    return resolved


def _current(records):
    latest = {}
    for entry in records:
        location = entry.location if isinstance(entry, _JsonLine) else "Studio review"
        data = entry.data if isinstance(entry, _JsonLine) else entry
        with _record_errors(location):
            if not isinstance(data, dict):
                raise ConfigError("Expected a review object")
            record = data.get("decision_record", data)
            if record is None:
                continue
            if not isinstance(record, dict) or record.get("visibility") != "revealed":
                raise ConfigError("Expected a revealed review decision")
            key = record.get("assignment_id") or record.get("decision_id")
            version = record.get("assignment_version", 0)
            if not isinstance(key, str) or type(version) is not int or record.get("status") not in ("selected", "cleared"):
                raise ConfigError("Invalid review decision")
            if key not in latest or version >= latest[key].data.get("assignment_version", 0):
                latest[key] = _JsonLine(record, location)
    return [r for r in latest.values() if r.data["status"] == "selected"]


def _review_pairs(records, resolve=None, root=Path(".")):
    for entry in _current(records):
        with _record_errors(entry.location):
            pair = _review_pair(entry.data, resolve, root)
            _validate_fields(vars(pair))
            if pair.chosen_audio == pair.rejected_audio:
                raise ConfigError("Preference candidates must differ")
        yield replace(pair, source_location=entry.location)


def _review_pair(record, resolve, root):
    candidates = record.get("candidates")
    axes = record.get("common_axes", {})
    if not isinstance(candidates, list) or len(candidates) != 2 or not isinstance(axes, dict):
        raise ConfigError("Expected two revealed review candidates")
    for candidate in candidates:
        if (
            not isinstance(candidate, dict)
            or not isinstance(candidate.get("label"), str)
            or not candidate["label"]
            or not isinstance(candidate.get("sample_ref"), dict)
            or not candidate["sample_ref"]
            or not isinstance(candidate.get("recorded_conditions", {}), dict)
        ):
            raise ConfigError("Invalid review candidate")
    chosen, rejected = candidates
    if chosen["label"] != record.get("choice_label"):
        chosen, rejected = rejected, chosen
    if (
        chosen["label"] != record.get("choice_label")
        or chosen["label"] == rejected["label"]
        or chosen["sample_ref"] != record.get("chosen_ref")
        or chosen["sample_ref"] == rejected["sample_ref"]
    ):
        raise ConfigError("Inconsistent selected review")
    conditions = dict(chosen.get("recorded_conditions", {}))

    def media(candidate):
        ref = candidate["sample_ref"]
        if resolve and ("run_id" in ref or "artifact_id" in ref):
            result = resolve(ref)
            if isinstance(result, tuple):
                result, extra = result
                if candidate is chosen:
                    conditions.update({k: v for k, v in extra.items() if k not in conditions})
            # A trusted artifact resolver checks its own output scope.
            return media_path(result, root, trusted_absolute=True)
        path = (
            candidate.get("audio_path")
            or ref.get("path")
            or candidate.get("recorded_conditions", {}).get("audio_path")
        )
        return media_path(path, root)

    winner, loser = media(chosen), media(rejected)
    prompt = (
        conditions.get("style_prompt")
        or conditions.get("prompt")
        or conditions.get("caption")
        or axes.get("prompt_id", "")
    )
    return PreferencePair(
        prompt,
        conditions.get("lyrics") or "",
        winner,
        loser,
        metadata={
            **axes,
            "decision_id": record.get("decision_id"),
            "assignment_id": record.get("assignment_id"),
            "chosen_ref": chosen["sample_ref"],
            "rejected_ref": rejected["sample_ref"],
            "recorded_conditions": conditions,
        },
    )


def export_review_decisions_to_preference_jsonl(records, output_path=None, *, resolve=None):
    """Return UTF-8 JSONL for a download, optionally writing the same dataset to disk."""
    if hasattr(records, "selected_decisions"):
        resolve = resolve or _project_resolver(records.root)
        records = records.selected_decisions()
    return write_preference_pairs(list(_review_pairs(records, resolve)), output_path)


def _pair_key(row):
    return row["prompt"], row.get("lyrics", ""), Path(row["chosen_audio"]), Path(row["rejected_audio"])


def write_preference_pairs(rows, output_path=None, *, append_unique=False):
    if any(not isinstance(row, PreferencePair) for row in rows):
        raise ConfigError("Expected paired decisions for export")
    if not rows:
        raise ConfigError("No selected review decisions")
    seen = set()
    if append_unique and output_path is not None and Path(output_path).is_file():
        with Path(output_path).open(encoding="utf-8") as stream:
            seen.update(_pair_key(json.loads(line)) for line in stream if line.strip())
    lines = []
    for row in rows:
        data = asdict(row)
        if append_unique:
            key = _pair_key(data)
            if key in seen:
                continue
            seen.add(key)
        del data["source_location"]
        lines.append(json.dumps(data, default=str, ensure_ascii=False, allow_nan=False) + "\n")
    content = "".join(lines)
    if output_path is not None:
        with Path(output_path).open("a" if append_unique else "w", encoding="utf-8") as stream:
            stream.write(content)
    return content


def review_media(resolver, ref):
    from arrietty.training.review_store import validate_ref

    key = validate_ref(ref.get("run_id"), ref.get("artifact_id"))
    _, path = resolver.resolve(key)
    if path.suffix.lower() in (".mid", ".midi"):
        raise ConfigError("Preference training requires audio")
    root, item = resolver.indexed[key]
    evaluation = item.get("evaluation") or {}
    if not isinstance(evaluation, dict):
        raise ConfigError("Invalid artifact evaluation")
    prompt_id = evaluation.get("prompt_id")
    config = root / "config.resolved.yaml"
    if config.is_file() and not config.is_symlink():
        try:
            settings = yaml.safe_load(config.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise ConfigError("Invalid resolved YAML") from exc
        evaluation = settings.get("eval", {}) if isinstance(settings, dict) else None
        suite = evaluation.get("prompt_suite", {}) if isinstance(evaluation, dict) else None
        if suite is None and isinstance(evaluation, dict):
            return path, {}
        cases = suite.get("cases", []) if isinstance(suite, dict) else None
        if not isinstance(cases, list) or any(
            not isinstance(case, dict) or not isinstance(case.get("id"), str)
            or any(not isinstance(case.get(k, ""), str) for k in ("style_prompt", "lyrics"))
            for case in cases
        ):
            raise ConfigError("Invalid resolved evaluation prompt suite")
        for case in cases:
            if case["id"] == prompt_id:
                return path, {k: case[k] for k in ("style_prompt", "lyrics") if k in case}
    return path, {}


def _project_resolver(root):
    from types import SimpleNamespace

    from arrietty.training.review_resolver import _Problem, _Resolver
    from arrietty.training.run_store import RunStore

    root = Path(root).resolve()
    registry = RunStore(root)

    def checked_output(path):
        output = (root / path).resolve()
        output.relative_to(root)
        return output

    resolver = _Resolver(SimpleNamespace(get_run=registry.get), checked_output)

    def resolve(ref):
        try:
            return review_media(resolver, ref)
        except (_Problem, ValueError, OSError) as exc:
            raise ConfigError(f"Unresolved review sample: {exc}") from exc

    return resolve


def _studio(directory, *, project_root=None, resolve=None):
    from arrietty.training.review_store import ReviewStore

    directory = Path(directory).resolve()
    root = directory.parent if directory.name == ".arrietty" else directory
    if (root / ".arrietty/reviews.sqlite3").is_file():
        yield from _review_pairs(ReviewStore(root).selected_decisions(), resolve or _project_resolver(root))
    else:
        paths = [directory] if directory.is_file() else sorted(directory.glob("*.jsonl"))
        if not paths:
            raise ConfigError("Expected Studio project, review state directory or decision JSONL")
        resolver = resolve or _project_resolver(project_root or paths[0].parent)
        yield from _review_pairs((r for p in paths for r in _records(p)), resolver, paths[0].parent)


def score_for_preference(scorer, candidates, *, prompt, lyrics):
    """Keep single-component diagnostics out of ranking and policy updates."""
    return _validate_preference_results(scorer.score(candidates, prompt=prompt, lyrics=lyrics))


def _validate_preference_results(results):
    if any(hasattr(result, "breakdown") and len(result.breakdown) < 2 for result in results):
        raise ConfigError("Single-reward optimization blocked against reward hacking")
    return results


def raw_preference_scores(chosen, rejected, minimum=0.05):
    """Require a raw margin and majority agreement, independent of pool normalization."""
    # CompositeRewardScorer already negates whisper_wer before storing the breakdown.
    high, low = chosen.breakdown, rejected.breakdown
    if high.keys() != low.keys() or not high or chosen.score <= rejected.score:
        return None
    if sum(high[k] > low[k] for k in high) <= len(high) / 2:
        return None
    a, b = sum(high.values()) / len(high), sum(low.values()) / len(low)
    return (a, b) if a > b and a - b >= minimum else None


def build_auto_preference_pairs(
    candidates, *, prompt, lyrics="", scorer=None, preference_min_margin=0.05, ranked_pairs=False, metadata=None,
    scored_results=None,
):
    # Direct callers supply trusted files. Dataset inputs have already been scoped.
    candidates = [media_path(p, Path.cwd(), trusted_absolute=True) for p in candidates]
    if scored_results is not None:
        if scorer is not None or len(scored_results) != len(candidates):
            raise ConfigError("Supply one precomputed result per candidate and no scorer")
        results = _validate_preference_results(scored_results)
    else:
        if scorer is None:
            from arrietty.training.rewards import CompositeRewardScorer

            scorer = CompositeRewardScorer()
        results = score_for_preference(scorer, candidates, prompt=prompt, lyrics=lyrics)
    order = sorted(range(len(results)), key=lambda i: results[i].score, reverse=True)
    if len(order) < 2:
        raise ConfigError("Ranking requires at least two candidates")
    pairs = []
    for i, j in combinations(order, 2) if ranked_pairs else [(order[0], order[-1])]:
        scores = raw_preference_scores(results[i], results[j], preference_min_margin)
        if scores:
            hi, lo = scores
            pairs.append(
                PreferencePair(
                    prompt,
                    lyrics,
                    candidates[i],
                    candidates[j],
                    hi,
                    lo,
                    hi - lo,
                    source="auto",
                    metadata={
                        **(metadata or {}),
                        "chosen_rewards": results[i].breakdown,
                        "rejected_rewards": results[j].breakdown,
                    },
                )
            )
    return pairs


def load_preference_dataset(
    path=None,
    *,
    reviews_dir=None,
    project_root=None,
    manifest_root=None,
    resolve=None,
    preference_source="hybrid",
    human_pair_weight=2.0,
    scorer=None,
    auto_candidates_per_prompt=4,
    preference_min_margin=0.05,
    require_prompt=True,
):
    if preference_source not in ("auto", "reviews", "hybrid"):
        raise ConfigError("Invalid preference_source")
    output, decisions = [], []

    def add(row):
        if require_prompt and not row.prompt.strip():
            raise ConfigError(f"{row.source_location or 'Preference record'}: LM requires a non-empty prompt")
        source = "reviews" if row.source in ("reviews", "human", "studio") else row.source
        if source not in ("auto", "reviews"):
            raise ConfigError("Invalid preference record source")
        if isinstance(row, PreferencePair) and row.chosen_audio == row.rejected_audio:
            raise ConfigError("Preference candidates must differ")
        weight = _number(row.weight, "weight")
        if source == "reviews":
            weight *= _number(human_pair_weight, "human_pair_weight")
        if _number(weight, "Effective preference weight") <= 0:
            raise ConfigError("Preference weight must be positive")
        if preference_source in ("hybrid", source):
            output.append(replace(row, weight=weight))

    if project_root is None and reviews_dir and (Path(reviews_dir) / ".arrietty").is_dir():
        project_root = Path(reviews_dir)
    trusted = tuple(Path(r) for r in (project_root, manifest_root) if r is not None)
    if reviews_dir and preference_source != "auto":
        for pair in _studio(reviews_dir, project_root=project_root, resolve=resolve):
            add(pair)
    if path:
        if not Path(path).is_file():
            raise ConfigError(f"Missing preference dataset {path}")
        root = Path(path).resolve().parent
        for entry in _records(path):
            row = entry.data
            if row.get("kind") == "paired_review_decision" or "choice_label" in row or "decision_record" in row:
                decisions.append(entry)
                continue
            with _record_errors(entry.location):
                row.setdefault("lyrics", "")
                _validate_fields(row, require_prompt=require_prompt)
                if "candidates" in row:
                    extra = row.keys() - {"prompt", "lyrics", "metadata", "candidates", "source"}
                    if extra or row.get("source", "auto") != "auto":
                        raise ConfigError("Candidate groups require source auto and no pair or binary fields")
                    if not isinstance(row["candidates"], list):
                        raise ConfigError("Invalid candidate group")
                    if preference_source == "reviews":
                        continue
                    candidates = [media_path(p, root, trusted) for p in row["candidates"]]
                    if len(candidates) != auto_candidates_per_prompt:
                        raise ConfigError("Candidate count must match auto_candidates_per_prompt")
                    for pair in build_auto_preference_pairs(
                        candidates,
                        prompt=row["prompt"],
                        lyrics=row["lyrics"],
                        scorer=scorer,
                        preference_min_margin=preference_min_margin,
                        metadata=row.get("metadata"),
                    ):
                        add(replace(pair, source_location=entry.location))
                    continue
                binary = "is_desirable" in row
                if binary and type(row["is_desirable"]) is not bool:
                    raise ConfigError("is_desirable must be boolean")
                for key in ("audio",) if binary else ("chosen_audio", "rejected_audio"):
                    row[key] = media_path(row[key], root, trusted)
                record = BinaryFeedbackRecord if binary else PreferencePair
                add(record(**row, source_location=entry.location))
        if decisions and preference_source != "auto":
            for pair in _review_pairs(decisions, resolve or _project_resolver(project_root or root), root):
                add(pair)
    return output
