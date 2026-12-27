"""Declarative single-source-of-truth manifest contract for Arrietty backends.

Each registered backend declares its metadata once as a frozen ``BackendManifest``
inside ``arrietty.manifests.*``. The 12 legacy central registry modules project
their historical mappings and helpers directly from ``BACKEND_MANIFESTS`` so
existing imports, tests, model cards, notices, and generated docs stay 100%
backward-compatible without maintaining parallel tables.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from types import MappingProxyType
from typing import Any, Literal, Mapping
from urllib.parse import urlparse

LicenseStatus = Literal["standard", "non_commercial", "conditional"]
SupportLevel = Literal["implemented", "limited", "experimental"]
GenerationAdapterPolicy = Literal["optional-base", "required", "branch-specific"]


@dataclass(frozen=True, slots=True)
class BackendLicense:
    status: LicenseStatus
    non_commercial: bool
    gated: bool
    note: str
    sources: tuple[str, ...]
    terms_correction: str | None = None


@dataclass(frozen=True, slots=True)
class Provenance:
    backend: str
    upstreams: tuple[tuple[str, str], ...]
    supply_note: str
    additional_terms: str
    source_paths: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ReadinessSpec:
    support: SupportLevel
    note: str
    terms: str


@dataclass(frozen=True, slots=True)
class InstallPolicySpec:
    installer: Literal["uv", "pip"] | None
    profile: str | None = None
    group: str = "pip"
    python_version: str | None = None


@dataclass(frozen=True, slots=True)
class BackendProductionSpec:
    python: str
    imports: tuple[str, ...]
    sampling: str
    commercial: str
    notes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class VendorContract:
    label: str
    required_files: tuple[str, ...] = ()

    @property
    def required(self) -> bool:
        return bool(self.required_files)


@dataclass(frozen=True, slots=True)
class OptimizationCapabilities:
    frozen_int8: bool = False
    frozen_nf4: bool = False
    frozen_convrot8: bool | None = None
    frozen_fp8_scaled: bool = False
    frozen_quantization_modes: tuple[str, ...] | None = None
    gradient_checkpointing: bool = False
    phase_cpu_offload_modes: tuple[str, ...] = ()
    transformer_block_swap_modes: tuple[str, ...] = ()
    precompute_vae_latents: bool = False
    precompute_conditioning_embeddings: bool = False
    offload_encoder: bool = False
    offload_encoder_modes: tuple[str, ...] | None = None
    supported_optimizers: tuple[str, ...] = ("adamw",)

    def __post_init__(self) -> None:
        if self.frozen_convrot8 is None:
            object.__setattr__(self, "frozen_convrot8", self.frozen_int8)
        if self.frozen_quantization_modes is None:
            supported = self.frozen_int8 or self.frozen_nf4 or self.frozen_convrot8 or self.frozen_fp8_scaled
            object.__setattr__(self, "frozen_quantization_modes", ("train",) if supported else ())
        if self.offload_encoder_modes is None:
            object.__setattr__(self, "offload_encoder_modes", ("train",) if self.offload_encoder else ())


@dataclass(frozen=True, slots=True)
class PlatformConstraintSpec:
    windows_note: str | None = None
    evidence: tuple[str, ...] = ()
    linux_note: str = ""
    triton_lock_version: str | None = None
    windows_extra_note: str = ""
    windows_extra_evidence: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ConfigSpec:
    section: str
    deferred_audio_input: bool = False
    dataset_optional: bool = False


def _freeze_metadata(value: Any) -> Any:
    """Recursively freeze dict/list metadata inside a ``BackendManifest``."""
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze_metadata(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_metadata(v) for v in value)
    return value


def thaw_metadata(value: Any) -> Any:
    """Materialize independent mutable dict/list copies from frozen manifest metadata."""
    if isinstance(value, (MappingProxyType, dict)):
        return {k: thaw_metadata(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [thaw_metadata(v) for v in value]
    return value


_COMMIT_SHA_RE = re.compile(r"\A[0-9a-f]{40}\Z")
_COPYLEFT_RE = re.compile(
    r"(?<![A-Za-z])(?:a|l)?gpl(?![A-Za-z])|gnu\s+(?:affero\s+|lesser\s+)?general\s+public\s+license",
    re.IGNORECASE,
)
_REPO_URL_FORBIDDEN_CHARS = frozenset(" \t\r\n;|&$`<>\"'\\")


def validate_commit_sha(sha: str) -> str:
    """Require an exact 40-character lowercase hexadecimal Git commit SHA."""
    if not isinstance(sha, str) or not _COMMIT_SHA_RE.match(sha):
        raise ValueError(
            f"commit_sha must be a 40-character lowercase hex commit SHA (got {sha!r})"
        )
    return sha


def validate_repo_url(url: str) -> str:
    """Require a clean HTTPS Git repository URL with no credentials or shell metacharacters."""
    if not isinstance(url, str) or not url:
        raise ValueError("repo_url must be a non-empty HTTPS URL")
    if any(ch in _REPO_URL_FORBIDDEN_CHARS for ch in url):
        raise ValueError(f"repo_url contains forbidden whitespace or shell characters: {url!r}")
    parsed = urlparse(url)
    if parsed.scheme != "https":
        raise ValueError(f"repo_url must use https:// scheme (got {url!r})")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError(f"repo_url must not contain embedded credentials: {url!r}")
    if not parsed.hostname or not parsed.path or parsed.path == "/":
        raise ValueError(f"repo_url must specify a host and repository path: {url!r}")
    return url


def is_copyleft_license(license_text: str) -> bool:
    """Return True if ``license_text`` indicates a GPL/AGPL/LGPL copyleft license."""
    if not isinstance(license_text, str):
        return False
    return bool(_COPYLEFT_RE.search(license_text))


@dataclass(frozen=True, slots=True)
class UpstreamPin:
    repo_url: str
    commit_sha: str
    spdx_license: str
    isolation_policy: Literal["isolated_uv_subprocess", "core_safe"] = "isolated_uv_subprocess"
    weight_access: Literal["public_hf", "gated_hf_token", "manual_local", "bundled"] = "public_hf"
    allow_auto_fetch: bool = False

    def __post_init__(self) -> None:
        validate_repo_url(self.repo_url)
        validate_commit_sha(self.commit_sha)
        if not isinstance(self.spdx_license, str) or not self.spdx_license.strip():
            raise ValueError("UpstreamPin.spdx_license must be a non-empty SPDX identifier or license string")
        if self.isolation_policy not in ("isolated_uv_subprocess", "core_safe"):
            raise ValueError(f"Invalid isolation_policy: {self.isolation_policy!r}")
        if self.weight_access not in ("public_hf", "gated_hf_token", "manual_local", "bundled"):
            raise ValueError(f"Invalid weight_access: {self.weight_access!r}")
        if is_copyleft_license(self.spdx_license) and self.isolation_policy == "core_safe":
            raise ValueError(
                f"Copyleft license {self.spdx_license!r} cannot use isolation_policy='core_safe'; "
                "must use 'isolated_uv_subprocess'."
            )


TASK_GROUPS: tuple[str, ...] = (
    "Music & Song Generation",
    "Sound Effects & Foley",
    "Vocals, Singing & Speech",
    "MIDI & Symbolic Music",
    "Audio Processing & Stems",
    "Analysis & Transcription",
)

TASK_SUBTASKS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "Music & Song Generation": (
        "Songs & Lyrics",
        "Instrumental & Text-to-Music",
        "Accompaniment & Stems",
    ),
    "Sound Effects & Foley": (
        "Text-to-SFX & Audio",
        "Video-to-Audio & Foley",
    ),
    "Vocals, Singing & Speech": (
        "Singing Synthesis (SVS)",
        "Voice Conversion (SVC / VC)",
        "Speech, Cloning & Editing",
    ),
    "MIDI & Symbolic Music": (
        "Symbolic Generation",
        "Editing & Arrangement",
        "MIDI-to-Audio Render",
    ),
    "Audio Processing & Stems": (
        "Source Separation",
        "Restoration & Mastering",
        "Transform & Neural Codecs",
    ),
    "Analysis & Transcription": (
        "Captioning & Audio LLMs",
        "Audio-to-MIDI Transcription",
        "Embeddings & Retrieval",
    ),
})


@dataclass(frozen=True, slots=True)
class BackendManifest:
    id: str
    card: Mapping[str, Any]
    weights: Mapping[str, Any]
    license: BackendLicense
    provenance: Provenance
    readiness: ReadinessSpec | None
    extras: str | None
    install_policy: InstallPolicySpec
    production_spec: BackendProductionSpec
    vendor_contract: VendorContract
    generation_capabilities: GenerationAdapterPolicy
    optimization_capabilities: OptimizationCapabilities | None = None
    optimization_exclusion: str | None = None
    config_spec: ConfigSpec | None = None
    platform: PlatformConstraintSpec = field(default_factory=PlatformConstraintSpec)
    upstream_pin: UpstreamPin | None = None
    precompute_exclusion: str | None = None

    def __post_init__(self) -> None:
        if not self.id or not self.id.strip():
            raise ValueError("BackendManifest.id must be non-empty")
        if self.provenance.backend != self.id:
            raise ValueError(
                f"BackendManifest.provenance.backend ({self.provenance.backend!r}) != id ({self.id!r})"
            )
        if self.optimization_capabilities is not None and self.optimization_exclusion is not None:
            raise ValueError(
                f"{self.id}: optimization_capabilities and optimization_exclusion are mutually exclusive"
            )
        if self.optimization_capabilities is None and self.optimization_exclusion is None:
            raise ValueError(
                f"{self.id}: must declare either optimization_capabilities or optimization_exclusion"
            )
        if self.precompute_exclusion is not None:
            if self.precompute_exclusion not in (
                "audio_only_unconditional", "output_projection_only", "external_subprocess_or_jax",
            ):
                raise ValueError(f"{self.id}: invalid precompute_exclusion")
            caps = self.optimization_capabilities
            if caps and (caps.precompute_vae_latents or caps.precompute_conditioning_embeddings):
                raise ValueError(f"{self.id}: precompute support and exclusion are mutually exclusive")
        task = self.card.get("task") if isinstance(self.card, Mapping) else None
        if not isinstance(task, Mapping):
            raise ValueError(f"{self.id}: card.task must be a mapping")
        group = task.get("group")
        if group not in TASK_SUBTASKS:
            raise ValueError(
                f"{self.id}: card.task.group {group!r} not in canonical TASK_GROUPS {TASK_GROUPS!r}"
            )
        subtask = task.get("subtask")
        allowed_subtasks = TASK_SUBTASKS[group]
        if subtask not in allowed_subtasks:
            raise ValueError(
                f"{self.id}: card.task.subtask {subtask!r} not in allowed subtasks "
                f"for {group!r}: {allowed_subtasks!r}"
            )
        object.__setattr__(self, "card", _freeze_metadata(self.card))
        object.__setattr__(self, "weights", _freeze_metadata(self.weights))


# ---------------------------------------------------------------------------
# Compact declarative helpers shared by manifest family modules
# ---------------------------------------------------------------------------

HF_BASE = "https://huggingface.co/"
GH_BASE = "https://github.com/"
GH_RAW = "https://raw.githubusercontent.com/"
GH_MEDIA = "https://media.githubusercontent.com/media/"
AUDIO_MIDI_IMPORTS = ("numpy", "soundfile", "mido")
PROJECTION_IMPORTS = (*AUDIO_MIDI_IMPORTS, "torch")


def license_row(
    status: LicenseStatus,
    note: str,
    *sources: str,
    non_commercial: bool = False,
    gated: bool = False,
    terms_correction: str | None = None,
) -> BackendLicense:
    return BackendLicense(status, non_commercial, gated, note, sources, terms_correction)


def provenance_row(
    backend: str,
    upstreams: tuple[tuple[str, str], ...],
    supply_note: str,
    *,
    terms: str = "",
    paths: tuple[str, ...] = (),
) -> Provenance:
    return Provenance(
        backend,
        upstreams,
        supply_note,
        terms,
        (f"src/arrietty/model_backends/{backend}.py", *paths),
    )


def audio_production_spec(imports: tuple[str, ...], commercial: str, native: str) -> BackendProductionSpec:
    return BackendProductionSpec("3.10-3.11", imports, "full-if-assets", commercial, (native,))


def platform_record(status: str, note: str, *evidence: str) -> dict[str, Any]:
    return {"status": status, "note": note, "evidence": list(evidence)}


def build_platform_entry(backend: str, spec: PlatformConstraintSpec) -> dict[str, dict[str, Any]]:
    entry: dict[str, dict[str, Any]] = {
        "linux": platform_record(
            "release_target",
            "Linux is the release target; this is not execution evidence for every variant or operation.",
            "README.md",
            "src/arrietty/backend_install_policy.py",
        ),
        "windows": platform_record(
            "unverified",
            "Native Windows execution is unverified and is not a release support promise.",
            "README.md",
            "src/arrietty/backend_install_policy.py",
        ),
    }
    if spec.windows_note is not None:
        entry["windows"] = platform_record(
            "conditional",
            spec.windows_note + " Native Windows execution remains unverified.",
            *spec.evidence,
        )
        if spec.linux_note:
            entry["linux"]["note"] += " " + spec.linux_note
            entry["linux"]["evidence"].extend(spec.evidence)
    if spec.triton_lock_version is not None:
        win = entry["windows"]
        win["status"] = "conditional"
        win["note"] += (
            f" The optional historical {backend} bootstrap lock pins triton=={spec.triton_lock_version}, "
            "whose PyPI release has no Windows wheel; current managed profiles are separate."
        )
        win["evidence"].extend([
            f"environments/{backend}.txt",
            "scripts/bootstrap_backend_env.py",
            f"https://pypi.org/project/triton/{spec.triton_lock_version}/#files",
        ])
    if spec.windows_extra_note:
        entry["windows"]["note"] += spec.windows_extra_note
    if spec.windows_extra_evidence:
        entry["windows"]["evidence"].extend(spec.windows_extra_evidence)
    return entry


# Card builders (mirrors backend_model_card_data.py)
def card_training(kind: str, label: str, status: str = "supported") -> dict[str, Any]:
    return {"kind": kind, "label": label, "status": status}


def card_variant(identifier: str, meaning: str, *paths: str, availability: str = "configured") -> dict[str, Any]:
    return {"id": identifier, "meaning": meaning, "paths": list(paths), "availability": availability}


def card_preset(identifier: str, meaning: str, *paths: str) -> dict[str, Any]:
    return {"id": identifier, "meaning": meaning, "paths": list(paths)}


def card_alternative(scope: str, when: str, *options: str, rule: str = "at_least_one", note: str = "") -> dict[str, Any]:
    return {"scope": scope, "when": when, "options": [option.split() for option in options], "rule": rule, "note": note}


def card_conditional(when: str, columns: str, note: str = "") -> dict[str, Any]:
    return {"when": when, "required_columns": columns.split(), "note": note}


def card_dataset(
    fmt: str,
    required: str,
    example: Any,
    *,
    preflight: str = "",
    optional: str = "",
    choices: tuple[Any, ...] | list[Any] = (),
    conditional: tuple[Any, ...] | list[Any] = (),
    notes: tuple[Any, ...] | list[Any] = (),
    example_note: str = "Illustrative input; paths are placeholders and must refer to suitable local data.",
) -> dict[str, Any]:
    return {
        "format": fmt,
        "required_columns": required.split(),
        "optional_columns": optional.split(),
        "preflight_required_columns": preflight.split(),
        "alternatives": list(choices),
        "conditional_requirements": list(conditional),
        "example": example,
        "example_note": example_note,
        "notes": list(notes),
    }


def card_smoke(
    variant: str,
    mode: str,
    interface: str,
    peak: float,
    conditions: str,
    *,
    gpu: str = "NVIDIA GeForce RTX 5090",
) -> dict[str, Any]:
    return {
        "variant": variant,
        "mode": mode,
        "interface": interface,
        "gpu": gpu,
        "peak_allocated_mib": peak,
        "metric": "torch.cuda.max_memory_allocated in MiB",
        "conditions": conditions,
        "review_status": "Measured; same-attempt device identity and peak reviewed and accepted.",
        "limitation": "Smoke allocated peak, not a minimum, reserved peak, or full-training requirement.",
    }


def card_smoke_t4(variant: str, mode: str, peak: float, conditions: str) -> dict[str, Any]:
    return card_smoke(variant, mode, "native", peak, conditions, gpu="Tesla T4 (Google Colab)")


def card_record(
    name: str,
    group: str,
    task: str,
    training: list[dict[str, Any]],
    inference: list[str],
    variants: list[dict[str, Any]],
    dataset: dict[str, Any],
    evidence: list[str],
    *,
    subtask: str = "",
    limitations: tuple[str, ...] | list[str] = (),
    paper_urls: tuple[str, ...] | list[str] = (),
    presets: tuple[dict[str, Any], ...] | list[dict[str, Any]] = (),
    smoke: tuple[dict[str, Any], ...] | list[dict[str, Any]] = (),
) -> dict[str, Any]:
    return {
        "display_name": name,
        "task": {"group": group, "subtask": subtask, "label": task, "evidence": list(evidence)},
        "training_kinds": [{**item, "evidence": list(evidence)} for item in training],
        "inference_modes": [{"label": label, "evidence": list(evidence)} for label in inference],
        "variants": variants,
        "presets": list(presets),
        "dataset": {**dataset, "evidence": list(evidence)},
        "paper_urls": list(paper_urls),
        "limitations": list(limitations),
        "smoke": list(smoke),
    }


# Weight-source builders (mirrors backend_weight_source_data.py)
def weight_refs(value: str) -> list[dict[str, Any]]:
    result = []
    for part in value.split(";"):
        part = part.strip()
        if not part:
            continue
        path, _, names = part.partition(":")
        if "/" not in path:
            path = f"src/arrietty/{path}"
        result.append({
            "path": path,
            "symbols": [name.strip() for name in names.split(",") if name.strip()],
        })
    return result


def weight_source(
    kind: str,
    label: str,
    url: str | None,
    variants: str,
    revision: str | None,
    evidence: str,
) -> dict[str, Any]:
    return {
        "kind": kind,
        "label": label,
        "url": url,
        "variant_ids": variants.split(),
        "revision": revision,
        "evidence": weight_refs(evidence),
    }


def weight_main(
    url: str,
    variants: str,
    revision: str | None,
    evidence: str,
    label: str = "main model",
) -> dict[str, Any]:
    return weight_source("main_model", label, url, variants, revision, evidence)


def weight_aux(
    label: str,
    url: str | None,
    variants: str,
    revision: str | None,
    evidence: str,
) -> dict[str, Any]:
    return weight_source("auxiliary", label, url, variants, revision, evidence)


def weight_config(
    label: str,
    url: str,
    variants: str,
    revision: str | None,
    evidence: str,
) -> dict[str, Any]:
    return weight_source("configuration", label, url, variants, revision, evidence)


def weight_dataset(
    label: str,
    url: str,
    variants: str,
    revision: str | None,
    evidence: str,
) -> dict[str, Any]:
    return weight_source("dataset", label, url, variants, revision, evidence)


def weight_record(
    mode: str,
    sources: list[dict[str, Any]],
    *,
    note: str,
    local: str = "",
    unknowns: tuple[str, ...] = (),
    refs: str = "",
) -> dict[str, Any]:
    dispatcher = "checkpoints.py:missing_checkpoints,download_required_checkpoints"
    return {
        "supply_mode": mode,
        "sources": sources,
        "local_input_keys": local.split(),
        "note": note,
        "unknowns": list(unknowns),
        "evidence": weight_refs(dispatcher + (";" + refs if refs else "")),
    }


# ---------------------------------------------------------------------------
# Central registry discovery
# ---------------------------------------------------------------------------

def _discover_manifests() -> Mapping[str, BackendManifest]:
    from arrietty.manifests import load_all_manifests

    return MappingProxyType(load_all_manifests())


BACKEND_MANIFESTS: Mapping[str, BackendManifest] = _discover_manifests()


def backend_manifest(backend: str) -> BackendManifest:
    """Return the frozen manifest for ``backend``; raises KeyError if absent."""
    return BACKEND_MANIFESTS[backend]


def all_manifest_ids() -> tuple[str, ...]:
    """Return every manifest ID in deterministic sorted order."""
    return tuple(sorted(BACKEND_MANIFESTS))
