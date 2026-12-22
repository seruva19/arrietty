# Upstream notice — MusiConGen

- **Project:** MusiConGen
- **Upstream:** https://github.com/YatingMusic/MusiConGen
- **Pinned revision:** `dee7536a5eb7f4a60e2d302dfc8c481ad4b5bdf0`
- **Source license:** MIT, retained verbatim in `LICENSE`.
- **Released-weight terms:** CC-BY-NC-4.0 inherited from the MusicGen model
  weights on which the published MusiConGen checkpoints are fine-tuned.

This snapshot supplies the modified AudioCraft runtime that implements
MusiConGen's chord-prefix, framewise chord, and beat conditioning. Model weights
are not bundled; Arrietty downloads the two pinned release files separately and
verifies their size and SHA-256 before any pickle-bearing checkpoint is loaded.

The retained AudioCraft evaluation grids use `AUDIOCRAFT_FAD_TF_BIN` and
`AUDIOCRAFT_VISQOL_BIN` for optional metric executables, with portable command
names as defaults. Arrietty's adapter, checkpoint-security, dataset, and graph
integration lives under `src/arrietty/`; the upstream source revision is also
recorded in `src/arrietty/assets/vendor.py`.

Prose-only modifications also apply to `audiocraft/audiocraft/grids/audiogen/audiogen_pretrained_16khz_eval.py`, `audiocraft/audiocraft/grids/compression/encodec_musicgen_32khz.py`, and `audiocraft/audiocraft/grids/musicgen/musicgen_pretrained_32khz_eval.py`; their commands and runtime behavior are unchanged.

The following redistributed files use neutral descriptions of current behavior and omit identified inactive comments; executable behavior is unchanged: `audiocraft/audiocraft/solvers/base.py`, `audiocraft/audiocraft/utils/export_legacy.py`.

The following redistributed files retain current behavior, limitations and attribution while using neutral comment or documentation wording and omitting identified inactive expressions: `audiocraft/audiocraft/modules/transformer.py`, `audiocraft/audiocraft/optim/fsdp.py`.
