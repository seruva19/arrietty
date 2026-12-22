# AGENTS.md — Arrietty Engineering & Architecture Guide

This document defines the architecture, modularity invariants, extension playbooks, and verification contracts for coding agents and contributors working on **Arrietty** (`v0.6.0+`). Keep every change aligned with these boundaries so new models, studio modes, and research methods strengthen the codebase instead of fragmenting it.

---

## 1. Architecture & Package Map

Arrietty is a local node-based music/audio Studio (`Setup`, `Graph`, and `Arrange` workspaces) and CLI (`arrietty`) covering **172 registered backends** grouped into a closed two-level taxonomy (`6` `TASK_GROUPS`, `17` `TASK_SUBTASKS` in `src/arrietty/backend_manifest.py`).

### Python Core vs. Per-Backend Layout (`src/arrietty/`)
- **Core engine (root of `src/arrietty/` — edit with care, keep `torch`-free at import time):**
  - Graph compiler, catalog & runtime: `graph.py`, `graph_compile*.py`, `graph_execution.py`, `graph_sink_select.py`, `graph_validate.py`, `graph_shared.py`, `graph_nodes.py`, `graph_catalog*.py`, `graph_templates.py`, `graph_control_flow.py`.
  - DSP, DAW & Score engines: `audio_dsp.py`, `audio_dsp_fx.py`, `daw_*.py`, `score_model.py`, `score_backends.py`.
  - Local HTTP / Studio API & security: `api.py`, `api_studio_*.py`, `api_scores.py`, `api_reviews.py`, `api_job_queue.py`, `api_run_logs.py`, `api_workspace.py`, `server_security.py`.
  - Contracts, config & environment infrastructure: `contracts.py`, `config.py`, `config_base.py`, `config_run.py`, `_compat_imports.py`, `backend_manifest.py`, `backend_environments.py`, `backend_preparation.py`, `backend_worker.py`, `owned_process.py`, `workspace_controls.py`, `studio_preflight.py`.
- **Per-backend subpackages (never dump per-backend modules into `src/arrietty/` root):**
  - `src/arrietty/manifests/` (`7` family modules + `__init__.py`): **single source of truth** (`BACKEND_MANIFESTS`) for all backend metadata.
  - `src/arrietty/model_backends/`: backend specs, node definitions, and template builders (`registry.py` auto-discovers modules exporting `BACKEND`).
  - `src/arrietty/configs/` & `src/arrietty/assets/`: per-backend config dataclasses and pinned asset/checkpoint loaders. Legacy `arrietty.config_<name>` and `arrietty.<name>_assets` imports remain supported lazily via `src/arrietty/_compat_imports.py`.
  - `src/arrietty/training/`: shared training, acceleration, alignment, reward, and inference libraries plus backend runners.
  - `src/arrietty/data/`: dataset validation, manifests, snapshots, and audio prep.

### Frontend (`frontend/src/` → committed `web/`)
- **Shell, canvas & panels:** `StudioApp.tsx`, `StudioShell.tsx`, `StudioChrome.tsx`, `StudioWorkspace.tsx`, `StudioRightDrawer.tsx`, `StudioSetup.tsx`, `FirstRunChooser.tsx`, `ArriettyNode.tsx`, `NodeInspector.tsx`, `ProblemsPanel.tsx`, `WorkflowReviewPanel.tsx`, `EpochSampleStack.tsx`.
- **Feature workspaces:** `frontend/src/daw/` (`ArrangeWorkspace.tsx`, `dawAudioEngine.ts`, `dawProjectState.ts`, `dawRecorder.ts`, `dawParityMath.ts`) and `frontend/src/score/` (`ScoreEditor.tsx`, `ScoreField.tsx`, `score-model.ts`, `score-synth.ts`).
- **Offline styling & build:** `frontend/src/styles/tokens.css` (6 themes: `moss`, `paper`, `midnight`, `dusk`, `ocean`, `ember`) and local `@fontsource/*` fonts. `vite.config.ts` uses `base: "./"` and outputs into `web/`, which **must be committed** so Python source/wheel installs run without Node.js.

---

## 2. Non-Negotiable Modularity & Contract Invariants

These invariants are enforced by automated tests and CI. Do not weaken or bypass them:

1. **Single-source declarative manifests (`tests/test_backend_manifest_single_source.py`):**
   - `BACKEND_MANIFESTS` must biject 1:1 with `all_backend_ids()`, use only canonical `TASK_GROUPS`/`TASK_SUBTASKS`, and declare `optimization_capabilities` XOR `optimization_exclusion`.
   - The 11 legacy registry modules (`backend_model_card_data.py`, `backend_weight_source_data.py`, `backend_licenses.py`, `backend_provenance.py`, `backend_readiness.py`, `backend_extras.py`, `backend_install_policy.py`, `production_specs.py`, `vendor_contracts.py`, `generation_capabilities.py`, `training/optimization_capabilities.py`) project read-only from `BACKEND_MANIFESTS`. **Never add hardcoded per-backend tables to those modules** (enforced by an AST test).
2. **Clean root & import stability (`tests/test_compat_imports.py`, `tests/test_release_backend_safety.py`):**
   - Never add per-backend `config_*.py` or `*_assets.py` files to `src/arrietty/` root.
   - Core modules (`arrietty.cli`, `arrietty.api`, `arrietty.graph`) must import cleanly **without** `torch`, `torchaudio`, `peft`, `transformers`, or `diffusers` installed.
   - Keep public imports stable via thin facades when splitting a module.
3. **Pure validation before I/O and subprocesses; explicit graph schema (`tests/test_current_graph_contract.py`):**
   - Validate configs, paths, and capabilities in pure Python before touching files, downloading assets, or spawning workers.
   - Preserve `GRAPH_VERSION = 8` normalization/compilation compatibility for existing saved workflows.
4. **Honest runtime defaults (Runtime Honesty Policy):**
   - Neural backend nodes default to `native` execution. Synthetic CPU stand-in fixtures are strictly gated behind `ARRIETTY_ALLOW_SYNTHETIC_CPU_ENGINE=1` for unit tests and must never appear as user-facing production defaults.
   - Never claim native neural fine-tuning or standalone base generation when a backend only supports a CPU preset/output projection or requires an adapter.
5. **Module size & decomposition discipline:**
   - Keep new modules focused (target: Python `<= 400` lines, TSX `<= 450` lines, TS utility modules `<= 300` lines, CSS `<= 400` lines, excluding declarative registry/manifest tables). Split cohesive helpers instead of growing existing large files.
6. **Packaging & asset parity (`tests/test_release_packaging.py`, `tests/test_pyproject_extras.py`):**
   - `[tool.setuptools.data-files]` in `pyproject.toml` must cover **every** file in `configs/**` and `web/assets/*`.
   - Each backend extra (and `all`) must cover its `BACKEND_PRODUCTION_SPECS.imports`.
   - Keep `scripts/**/*.sh` and `vendor/**/*.sh` strictly LF without BOM (`.gitattributes`).

---

## 3. Extension Playbooks

### A. Adding or Updating a Backend
1. **Scaffold & implement:** Use `scripts/new_backend.py` (or follow an existing family sibling) to create:
   - `src/arrietty/model_backends/<id>.py` exporting `BACKEND`, node specs, and template builders.
   - `src/arrietty/configs/<id>.py` (if dedicated config dataclass is needed) and `src/arrietty/assets/<id>.py` with immutable 40-hex commit SHA pins.
   - Runner/trainer logic in `src/arrietty/training/` reusing shared libraries (see Playbook B).
2. **Declare metadata once:** Add a frozen `BackendManifest` in the matching `src/arrietty/manifests/<family>.py` module with accurate `task` (`group`/`subtask`/`label`), `training_kinds`, `license` (`status`, `non_commercial`, `gated`, terms), `provenance`, `readiness`, `install_policy`, `production_spec`, `vendor_contract`, `generation_capabilities`, and `optimization_capabilities` (or `optimization_exclusion`).
3. **Wire integration points:**
   - Register any new `RunConfig` section in `src/arrietty/config_run.py`, re-export in `src/arrietty/config.py`, and wire `configs/serialization.py`, `checkpoints.py` / `checkpoint_paths.py`, `inference_capabilities.py`, `data/dataset_validation.py`, `graph_catalog_data.py`, and `training/post_train_sample.py` as applicable.
   - Add extras + `all` + `[tool.setuptools.data-files]` (`configs/<id>/*`) in `pyproject.toml`, isolated `environments/<profile>-uv.toml` if needed, and update the `<count>-backend` text in `notebooks/arrietty_demo.ipynb` (checked in `.github/workflows/ci.yml`). The graph template tests discover backends via `iter_backend_modules()`.
4. **Regenerate derived artifacts** (Section 5) and run `scripts/validate_workflows.py` plus manifest/packaging/doc tests.

### B. Implementing a New Research Paper or Training / Inference Algorithm
**Extend shared libraries in `src/arrietty/training/` first — never duplicate training loops, losses, or acceleration hooks across individual backend files.**
- **Adapters, quantization & low-VRAM:** `peft_native.py` (`lora`, `dora_rows`, `lokr`, `loha`, `oft`, `lora_xs`, `pissa`), `frozen_quantization.py`, `convrot8.py`, `block_swap.py`, `model_optimization.py`, `optimization_capabilities.py`.
- **DiT / flow acceleration & inference:** `dit_acceleration.py` (`StepCacheSession`, `RuntimeQuantSession`, `CompileRuntimeSession`), `flow_losses.py`, `multilora.py`, `music_flow.py`.
- **Alignment, RL, rewards & metrics:** `preference_io.py`, `preference_losses.py` (`simpo_loss`, `orpo_loss`, `kto_loss`), `flow_grpo.py` (`Flow-GRPO` / `MixGRPO`), `rewards.py`, `audio_metrics.py`, `slider_training.py`.
- **Family trainers & shared policies:** `music_ar.py`, `music_vocal.py`, `music_captioning.py`, `music_analysis_native.py`, `music_dataset_prep.py`, `native_runner.py`, `configs/music_policies.py`.
- **Fail-closed capability flags:** New optional memory/acceleration/objective controls should default to fail-closed (`*_fail_if_unsupported = True`) when a backend does not support them, rather than silently becoming a no-op.
- **Studio surface:** Expose new algorithm parameters on existing shared policy nodes (`Optimizer`, `Memory / Optimization`, `Preference RL`, `Reward Scorer`, `Multi-LoRA Stack`) before creating single-backend nodes.

### C. Adding a New Studio Mode, Workspace, or UI Feature
1. **Isolate domain logic:** Put workspace state, engines, and pure math in a dedicated subpackage (like `frontend/src/daw/` or `frontend/src/score/`) and mount it cleanly in `StudioWorkspace.tsx` / `StudioChrome.tsx` / `StudioShell.tsx` (mark inactive graph views `inert` + `aria-hidden`).
2. **Theme & accessibility contract (`frontend/src/contrast-audit.test.ts`):**
   - Use semantic CSS variables from `frontend/src/styles/tokens.css` across all 6 themes (`moss`, `paper`, `midnight`, `dusk`, `ocean`, `ember`).
   - Maintain WCAG 2.2 AA contrast (`>= 4.5:1` text, `>= 3.0:1` icons/controls/card borders) and z-index/layout invariants (`frontend/src/canvas-interaction-regression.test.ts`).
3. **100% offline assets:** Never load external CDNs, remote fonts, or remote scripts in `frontend/` or `web/`. Bundle dependencies locally and keep `frontend/public/THIRD_PARTY_LICENSES.txt` synced via `npm run licenses:frontend`.
4. **Build & commit `web/`:** Run `npm run check && npm run test:ui && npm run licenses:frontend -- --check && npm run build`, and update `[tool.setuptools.data-files]` in `pyproject.toml` if built asset filenames change.

---

## 4. Isolation, Security, Licensing & Memory Rules

- **Copyleft & dependency isolation:** Any GPL/AGPL/LGPL or dependency-conflicting upstream integration must declare `UpstreamPin(isolation_policy="isolated_uv_subprocess")` and execute inside an isolated `environments/<name>-uv.toml` subprocess worker — never import copyleft code into core `arrietty`. Record exact code/weight licenses and `gated` flags in the backend's `BackendManifest`.
- **Worker env & VRAM hygiene (`tests/test_workspace_control_nodes.py`):**
  - Always launch subprocess workers through `_sanitized_worker_env()` in `src/arrietty/training/runtime.py` (strips `PYTHONPATH`, `PYTHONHOME`, `PYTHONSTARTUP`, `PYTHONUSERBASE`; sets `PYTHONNOUSERSITE=1`).
  - Call `flush_vram(load_torch=False)` at the end of in-process stages when `ARRIETTY_BACKEND_WORKER != "1"`.
- **Local HTTP & model-loading safety:**
  - Preserve loopback-only binding (`127.0.0.1`), `LocalOnlyMiddleware` (`Host`, `Sec-Fetch-Site`, `Origin`, `X-Frame-Options: DENY`, `CSP`), and project-root output path scoping (`src/arrietty/server_security.py`).
  - Disable `trust_remote_code` for stock Transformers loaders; backends requiring custom modeling code must load with `local_files_only=True`. Prefer `weights_only=True` for PyTorch checkpoints and document any legacy-pickle exception explicitly.
- **Public repo hygiene:** Never commit secrets, tokens, weights/checkpoints, local filesystem paths, runtime outputs, or internal planning directories (`.dev/`, `.private/`).

---

## 5. Never Hand-Edit Generated Files

Edit the source manifests, templates, or scripts, then regenerate:

| Generated artifact | Source of truth | Regenerate / Verify command |
| --- | --- | --- |
| `README.md`, `docs/backends/**`, `docs/common/nodes.md` | `src/arrietty/manifests/*.py`, `scripts/backend_doc_templates.py`, `scripts/node_doc_templates.py` | `python scripts/generate_backend_docs.py` (`--check`) |
| `THIRD_PARTY_NOTICES.md` | `BACKEND_MANIFESTS` (`license`, `provenance`, `readiness`) | `python scripts/generate_third_party_notices.py` (`--check`) |
| Example configs / manifests | `scripts/generate_backend_examples.py` | `python scripts/generate_backend_examples.py` |
| `frontend/public/THIRD_PARTY_LICENSES.txt` | `package-lock.json` | `npm run licenses:frontend` (`-- --check`) |
| `web/assets/*` | `frontend/src/**` | `npm run build` |

---

## 6. Verification Commands

Run from the repository root before committing:

```bash
# Python lint, targeted tests, and diff hygiene
python -m ruff check .
python -m pytest -q tests/test_backend_manifest_single_source.py tests/test_backend_docs.py tests/test_node_docs.py tests/test_third_party_notices.py
python scripts/validate_workflows.py
python scripts/generate_backend_docs.py --check
python scripts/generate_third_party_notices.py --check
python -m compileall -q src/arrietty
git diff --check

# Frontend checks (Node 22)
npm run check
npm run licenses:frontend -- --check
npm run test:ui
npm run build
```

**Windows packaging note:** Always set `PYTHONUTF8=1` before building `sdist`/`wheel` (`python -m build`) and inspect `sdist` archives via Python's `tarfile` module (not Windows `bsdtar`/`cp1251`) because upstream vendor license files include non-ASCII filenames.
