# Upstream notice - AudioCraft

- **Project:** AudioCraft (Meta / FAIR Speech & Audio)
- **Upstream URL:** https://github.com/facebookresearch/audiocraft
- **Pinned revision:** `896ec7c47f5e5d1e5aa1e4b260c4405328bf009d`
  (recorded in `src/arrietty/assets/vendor.py` for the backends `jasco`, `magnet`,
  `musicgen_style` and `audiogen`, which all share this single tree)
- **Snapshot date:** 2026-09-05
- **License:** MIT, retained at `LICENSE`. The separate weights license
  (CC-BY-NC-4.0, applying to the published model checkpoints rather than to this
  code) is retained at `LICENSE_weights`. Every source file keeps its original
  Meta copyright header referring to the root `LICENSE`.

This directory is a trimmed snapshot of the upstream repository. It contains only
what Arrietty needs to run the JASCO, MAGNeT, MusicGen-Style and AudioGen backends.

## Retained from upstream

| Path | Why |
| --- | --- |
| `audiocraft/` | The importable package used by the JASCO, MAGNeT, MusicGen and AudioGen integrations. Standalone grid modules containing upstream infrastructure defaults are excluded. |
| `config/` | Hydra configuration read by the retained training code. Environment-specific output, reference and scheduler values use caller-controlled environment variables or portable local defaults. |
| `assets/chord_to_index_mapping.pkl` | Chord symbol table passed explicitly by Arrietty as `chords_mapping_path` when constructing `JASCO.get_pretrained(...)`. |
| `LICENSE`, `LICENSE_weights` | Legally required; referenced by every source-file header. |
| `requirements.txt`, `setup.py` | Document the upstream dependency set that Arrietty's extras cite. |
| `.gitignore` | Upstream ignore rules, harmless and kept for a clean working tree. |

Presence markers checked by Arrietty (`src/arrietty/vendor_contracts.py`,
`scripts/fetch_vendor_assets.py`): `audiocraft/__init__.py`. It is retained.

## Trimmed from this snapshot

- **Docs and project meta:** `README.md`, `CHANGELOG.md`, `CONTRIBUTING.md`,
  `CODE_OF_CONDUCT.md`, `docs/`, `model_cards/`.
- **Demos and notebooks:** `demos/` (Gradio apps and notebooks for AudioGen,
  JASCO, MAGNeT, MusicGen and MusicGen-Style), `jasco_demo.ipynb` (~4.3 MB).
- **Media and sample assets:** every audio/tensor sample under `assets/`
  (`bach.mp3`, `bolero_ravel.mp3`, `electronic.mp3`, `epic.wav`,
  `CJ_Beatbox_Loop_05_90.wav`, `sep_drums_1.mp3`, `salience_1/2.wav`,
  `salience_1/2.th`, and the AudioGen sample clips) - demo inputs only.
- **Example datasets:** `dataset/example/` (audio plus JSON) and `egs/example/`
  (`data.jsonl`).
- **Tests:** `tests/` (upstream unit tests and their fixtures).
- **Upstream tooling and CI:** `.github/`, `Makefile`, `mypy.ini`, `setup.cfg`,
  `MANIFEST.in`, and `scripts/` (chord-map build/extract data-prep helpers plus
  the `mos.py` Flask listening-test survey app with its `static/` and
  `templates/`). Nothing in `audiocraft/` imports `scripts`.
- **Infrastructure-specific experiment grids:** twenty evaluation, cache,
  launcher and watermarking grids that embedded upstream storage, dataset,
  binary, scheduler or fleet-specific settings.

Users who need any of the removed material should fetch the upstream repository
at the pinned revision above.

## Arrietty modifications

Portable defaults in `config/config.yaml` and `config/teams/labs.yaml` replace
upstream organization-specific filesystem and scheduler values. The trim is
recorded above. Selective checkpoint modes that depended on an unpublished
xFormers module use PyTorch's public non-reentrant checkpoint implementation,
and SLURM scratch storage is selected through `AUDIOCRAFT_SLURM_TMPDIR` with the
system temporary directory as fallback. MusicGen-Style reference audio shorter
than a sampled style excerpt is cyclically extended, matching the retained
generation path's treatment of short references and avoiding an invalid crop.

Prose-only modifications also apply to `audiocraft/modules/conditioners.py`; runtime behavior is unchanged.

`audiocraft/modules/conditioners.py` describes the current base tokenizer interface without future-development commentary.

The following redistributed files use neutral descriptions of current behavior and omit identified inactive comments; executable behavior is unchanged: `audiocraft/solvers/base.py`, `audiocraft/solvers/musicgen.py`, `audiocraft/utils/export_legacy.py`.

The following redistributed files retain current behavior, limitations and attribution while using neutral comment or documentation wording and omitting identified inactive expressions: `audiocraft/modules/transformer.py`, `audiocraft/optim/fsdp.py`.
