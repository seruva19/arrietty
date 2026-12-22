"""Deterministic runtime compatibility patches for user-provisioned TANGO source.

TANGO source is licensed CC BY-NC-ND 4.0 and supplied by the user at an exact pinned
revision. Arrietty does not redistribute or edit that checkout. Every compatibility
change lives here and is applied in memory by `tango_import_context`.

Nothing in this module writes to, renames, or otherwise mutates any file under
the configured checkout. The patches rebind attributes on already-imported third-party modules
(`diffusers`, `librosa`) and, for `clap.save_p`, on a vendored module in memory once
it has been imported. The import hook is removed on exit; the guard on an imported
`clap.save_p` remains in that module.

Determinism contract:

* patches live in `TANGO_PATCHES`, a tuple - a fixed, declared order, never a set or
  dict iteration order;
* every entry is either applied or explicitly recorded as skipped, with its stable id;
* undo runs in exact reverse order of application, exception-safe: a failing undo never
  prevents the remaining ones, and the collected failures are re-raised at the end;
* the context manager yields a `TangoPatchRecord` naming exactly what was patched.

Re-entrancy: `diffusers.sd21_scheduler` rebinds `from_pretrained` on a GLOBAL diffusers
class, which is visible to every other backend running in the same process for the
duration of the context. Arrietty uses a re-entrancy COUNTER rather than refusing to
nest: `tango_import_context` is legitimately opened many times per run (bundle load,
then once per latent-cache batch in `audio_diffusion._tango_latents`), and nested or
interleaved opens inside one TANGO run are normal. Refusing to nest would turn a
harmless second open into a hard failure. The counter guarantees the patches are applied
once for the outermost context and their undo functions run when it exits; the
`clap.save_p` guard remains on an already imported module.
The counter is process-global and guarded by a lock; the patches themselves are
process-global state, so TANGO imports must not run concurrently with an unrelated
`DDPMScheduler.from_pretrained` in another thread.
"""

from __future__ import annotations

import functools
import importlib.abc
import logging
import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

LOGGER = logging.getLogger("arrietty.training.tango_patches")

UndoFn = Callable[[], None]

# Modules the vendored snapshot claims; saved and restored around the import context.
TANGO_TOP_LEVEL_MODULES = ("tango", "models", "tools", "audioldm")


@dataclass(frozen=True)
class TangoPatch:
    """One runtime compatibility change, identified by a stable string id."""

    patch_id: str
    reason: str
    required: bool
    needed: Callable[[], bool]
    apply: Callable[[], UndoFn]


@dataclass
class TangoPatchRecord:
    """What a single (outermost) `tango_import_context` actually did."""

    applied: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    nested_entries: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "applied": list(self.applied),
            "skipped": list(self.skipped),
            "nested_entries": self.nested_entries,
        }

    def summary(self) -> str:
        applied = ", ".join(self.applied) or "none"
        skipped = ", ".join(self.skipped) or "none"
        return f"tango runtime patches applied: [{applied}]; skipped: [{skipped}]"


def _needs_diffusers_randn_tensor() -> bool:
    import diffusers.utils

    return not hasattr(diffusers.utils, "randn_tensor")


def _apply_diffusers_randn_tensor() -> UndoFn:
    module = _install_tango_diffusers_compat()

    def undo() -> None:
        if module is not None:
            delattr(module, "randn_tensor")

    return undo


def _needs_librosa_pad_center() -> bool:
    import inspect
    import librosa.util

    parameters = list(inspect.signature(librosa.util.pad_center).parameters.values())
    return len(parameters) > 1 and parameters[1].kind is inspect.Parameter.KEYWORD_ONLY


def _apply_librosa_pad_center() -> UndoFn:
    import librosa.util

    original = librosa.util.pad_center

    def pad_center(data: Any, size: int, *args: Any, **kwargs: Any) -> Any:
        return _legacy_pad_center(original, data, size, *args, **kwargs)

    librosa.util.pad_center = pad_center
    return lambda: setattr(librosa.util, "pad_center", original)


def _needs_librosa_filters_mel() -> bool:
    import inspect
    import librosa.filters

    parameters = list(inspect.signature(librosa.filters.mel).parameters.values())
    return bool(parameters) and parameters[0].kind is inspect.Parameter.KEYWORD_ONLY


def _apply_librosa_filters_mel() -> UndoFn:
    import librosa.filters

    original = librosa.filters.mel

    def mel(*args: Any, **kwargs: Any) -> Any:
        return _legacy_mel(original, *args, **kwargs)

    librosa.filters.mel = mel
    return lambda: setattr(librosa.filters, "mel", original)


def _needs_sd21_scheduler() -> bool:
    from diffusers import DDPMScheduler

    return any("from_pretrained" in base.__dict__ for base in DDPMScheduler.__mro__)


def _apply_sd21_scheduler() -> UndoFn:
    state = _install_tango_scheduler_compat()
    if state is None:  # pragma: no cover - guarded by _needs_sd21_scheduler
        raise RuntimeError("diffusers.DDPMScheduler exposes no from_pretrained owner")
    owner, descriptor = state
    return lambda: setattr(owner, "from_pretrained", descriptor)



# --- clap.save_p ------------------------------------------------------------
#
# The pinned TANGO source calls `os.system("pip install deepdiff")` from
# `save_p` in audioldm/clap/open_clip/utils.py when the optional DeepDiff
# package is missing, behind a bare `except:`. The in-memory guard requires
# that optional dependency to be installed before execution.
#
# Unlike the other patches, the target is a module inside the vendored tree
# rather than an installed library, and it is imported by the caller *inside*
# the context — after the patches run. A meta-path finder therefore wraps the
# normal loader for that one module and rebinds `save_p` once the module has
# executed. Nothing on disk is touched.

_SAVE_P_MODULE = "audioldm.clap.open_clip.utils"


def _guard_save_p(module: Any) -> None:
    """Make `save_p` raise a conventional ImportError instead of shelling out to pip."""
    original = getattr(module, "save_p", None)
    if original is None or getattr(original, "__arrietty_guarded__", False):
        return

    @functools.wraps(original)
    def guarded(*args: Any, **kwargs: Any) -> Any:
        try:
            import deepdiff  # noqa: F401
        except ImportError as error:
            raise ImportError(
                "TANGO's save_p verification requires the optional 'deepdiff' package. "
                "Arrietty never installs packages during a run - install it before launch."
            ) from error
        return original(*args, **kwargs)

    guarded.__arrietty_guarded__ = True  # type: ignore[attr-defined]
    module.save_p = guarded


class _SavePLoader(importlib.abc.Loader):
    """Delegates to the real loader, then guards `save_p`."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def create_module(self, spec: Any) -> Any:
        return self._inner.create_module(spec)

    def exec_module(self, module: Any) -> None:
        self._inner.exec_module(module)
        _guard_save_p(module)


class _SavePFinder(importlib.abc.MetaPathFinder):
    """Claims exactly one module name and wraps whichever loader would serve it."""

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname != _SAVE_P_MODULE:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None and spec.loader is not None:
                spec.loader = _SavePLoader(spec.loader)
                return spec
        return None


def _needs_clap_save_p() -> bool:
    """Always: the pip call is in the pinned source regardless of the environment."""
    return True


def _apply_clap_save_p() -> UndoFn:
    finder = _SavePFinder()
    sys.meta_path.insert(0, finder)
    already = sys.modules.get(_SAVE_P_MODULE)
    if already is not None:  # imported by an earlier context that has since exited
        _guard_save_p(already)

    def undo() -> None:
        if finder in sys.meta_path:
            sys.meta_path.remove(finder)

    return undo


# Declared, fixed application order. Undo runs in exact reverse.
TANGO_PATCHES: tuple[TangoPatch, ...] = (
    TangoPatch(
        patch_id="diffusers.randn_tensor",
        reason="Pinned TANGO source imports diffusers.utils.randn_tensor, moved to diffusers.utils.torch_utils.",
        required=True,
        needed=_needs_diffusers_randn_tensor,
        apply=_apply_diffusers_randn_tensor,
    ),
    TangoPatch(
        patch_id="librosa.pad_center",
        reason="TANGO calls librosa.util.pad_center(data, size) positionally; size is keyword-only since Librosa 0.10.",
        required=False,
        needed=_needs_librosa_pad_center,
        apply=_apply_librosa_pad_center,
    ),
    TangoPatch(
        patch_id="librosa.filters_mel",
        reason="TANGO calls librosa.filters.mel(sr, n_fft, ...) positionally; all parameters are keyword-only since Librosa 0.10.",
        required=False,
        needed=_needs_librosa_filters_mel,
        apply=_apply_librosa_filters_mel,
    ),
    TangoPatch(
        patch_id="diffusers.sd21_scheduler",
        reason="TANGO fetches its DDPM schedule from stabilityai/stable-diffusion-2-1, whose scheduler subfolder is gone; substitute the identical config locally.",
        required=True,
        needed=_needs_sd21_scheduler,
        apply=_apply_sd21_scheduler,
    ),
    TangoPatch(
        patch_id="clap.save_p",
        reason="The pinned CLAP save_p shells out to pip to install DeepDiff; raise a conventional ImportError instead of installing packages mid-run.",
        required=True,
        needed=_needs_clap_save_p,
        apply=_apply_clap_save_p,
    ),
)

PATCH_IDS: tuple[str, ...] = tuple(patch.patch_id for patch in TANGO_PATCHES)

_LOCK = threading.RLock()
_DEPTH = 0
_RECORD: TangoPatchRecord | None = None
_UNDO: list[tuple[str, UndoFn]] = []


def last_patch_record() -> TangoPatchRecord | None:
    """The record of the most recent (or currently active) TANGO import context."""
    return _RECORD


def apply_tango_patches() -> tuple[TangoPatchRecord, list[tuple[str, UndoFn]]]:
    """Apply every needed patch in declared order; return the record and undo stack."""
    record = TangoPatchRecord()
    undo_stack: list[tuple[str, UndoFn]] = []
    for patch in TANGO_PATCHES:
        try:
            required = patch.needed()
        except ImportError:
            if patch.required:
                raise
            record.skipped.append(patch.patch_id)
            continue
        if not required:
            record.skipped.append(patch.patch_id)
            continue
        undo_stack.append((patch.patch_id, patch.apply()))
        record.applied.append(patch.patch_id)
    return record, undo_stack


def revert_tango_patches(undo_stack: list[tuple[str, UndoFn]]) -> None:
    """Undo in exact reverse order; one failure never skips the rest."""
    failures: list[str] = []
    for patch_id, undo in reversed(undo_stack):
        try:
            undo()
        except Exception as error:  # noqa: BLE001 - reported together below
            failures.append(f"{patch_id}: {error!r}")
    if failures:
        raise RuntimeError("failed to revert TANGO runtime patches: " + "; ".join(failures))


@contextmanager
def tango_import_context(vendor: Path) -> Iterator[TangoPatchRecord]:
    """Put the user-provisioned TANGO checkout on `sys.path` with runtime patches applied.

    Yields the `TangoPatchRecord` naming exactly which patch ids were applied and which
    were skipped, so a run can state what it patched. Nested entries reuse the outermost
    record and re-apply nothing (see the module docstring for why a counter, not a ban).
    """
    global _DEPTH, _RECORD, _UNDO

    value = str(vendor.resolve())
    old_modules = {name: sys.modules.get(name) for name in TANGO_TOP_LEVEL_MODULES}
    with _LOCK:
        outermost = _DEPTH == 0
        if outermost:
            record, undo_stack = apply_tango_patches()
            _RECORD, _UNDO = record, undo_stack
            LOGGER.info("%s", record.summary())
        else:
            assert _RECORD is not None
            record = _RECORD
            record.nested_entries += 1
        _DEPTH += 1
    sys.path.insert(0, value)
    try:
        yield record
    finally:
        if value in sys.path:
            sys.path.remove(value)
        for name, module in old_modules.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
        with _LOCK:
            _DEPTH -= 1
            if _DEPTH == 0:
                undo_stack, _UNDO = _UNDO, []
                revert_tango_patches(undo_stack)


def _install_tango_diffusers_compat() -> Any | None:
    """Expose the legacy utility import used by pinned official TANGO source."""
    import diffusers.utils

    if hasattr(diffusers.utils, "randn_tensor"):
        return None
    from diffusers.utils.torch_utils import randn_tensor

    diffusers.utils.randn_tensor = randn_tensor  # type: ignore[attr-defined]
    return diffusers.utils


def _install_tango_librosa_compat() -> list[tuple[Any, str, Any]]:
    """Accept positional calls used by Librosa 0.9-era official source."""
    import librosa.filters
    import librosa.util

    patched: list[tuple[Any, str, Any]] = []
    if _needs_librosa_pad_center():
        original = librosa.util.pad_center
        _apply_librosa_pad_center()
        patched.append((librosa.util, "pad_center", original))
    if _needs_librosa_filters_mel():
        original_mel = librosa.filters.mel
        _apply_librosa_filters_mel()
        patched.append((librosa.filters, "mel", original_mel))
    return patched


def _legacy_pad_center(original: Any, data: Any, size: int, *args: Any, **kwargs: Any) -> Any:
    return original(data, size=size, *args, **kwargs)


def _legacy_mel(original: Any, *args: Any, **kwargs: Any) -> Any:
    names = ("sr", "n_fft", "n_mels", "fmin", "fmax")
    kwargs.update(zip(names, args))
    return original(**kwargs)


def _install_tango_scheduler_compat() -> tuple[Any, Any] | None:
    """Replace Tango's removed SD 2.1 scheduler-only dependency locally."""
    from diffusers import DDPMScheduler

    owner = next((base for base in DDPMScheduler.__mro__ if "from_pretrained" in base.__dict__), None)
    if owner is None:
        return None
    descriptor = owner.__dict__["from_pretrained"]
    original = DDPMScheduler.from_pretrained

    def from_pretrained(cls: Any, source: Any, *args: Any, **kwargs: Any) -> Any:
        if str(source) == "stabilityai/stable-diffusion-2-1":
            return cls(
                beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear",
                num_train_timesteps=1000, prediction_type="v_prediction",
                clip_sample=False, steps_offset=1,
            )
        return original(source, *args, **kwargs)

    owner.from_pretrained = classmethod(from_pretrained)
    return owner, descriptor
