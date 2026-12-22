# MuCodec — vendored upstream snapshot

- **Upstream project:** MuCodec (Tencent AI Lab)
- **Upstream URL:** https://github.com/tencent-ailab/MuCodec
- **Pinned revision:** `128f91be6c1457fd4b8822042ec5994d6d58a70b` (MuCodec has no `VENDOR_SOURCES` entry in `src/arrietty/assets/vendor.py` because it is the Muse decoder rather than a backend of its own)
- **Snapshot date:** 2026-09-05
- **Used by Arrietty backend:** `muse` (audio decoding stage)

## License

- **Code:** MIT License — `vendor/MuCodec/LICENSE`
- **Model weights:** Creative Commons Attribution-NonCommercial 4.0 International (CC-BY-NC-4.0) — `vendor/MuCodec/LICENSE_weights`

Both files are retained verbatim. No other embedded third-party license copies exist in this tree.

## How Arrietty uses this tree

`src/arrietty/training/muse_decode.py` inserts the repository root on `sys.path`, `chdir`s into it,
loads `generate.py` by file path with `importlib`, and instantiates its `MuCodec` class to turn Muse
tokens into a 48 kHz stereo WAV (`code2sound`). `generate.py` pulls in `model.py`, which imports
`models.transformer_2d_flow` (→ `models.attention`), `libs.rvq.descript_quantize3`,
`tools.torch_tools`, `tools.get_melvaehifigan48k`, and `muq_dev.test` (shimmed away when `fairseq`
is absent, real when it is present). `generate.py` reads `configs/models/transformer2D.json`
relative to its own file. `src/arrietty/graph_paths.py` exposes this directory as the default
`mucodec_repo` path; `src/arrietty/production_preflight.py` and `src/arrietty/assets/runtime.py`
expect the downloaded weights `ckpt/mucodec.pt`, `muq_dev/muq.pt` and `tools/audioldm_48k.pth`
inside it (weights are gitignored and are not part of this snapshot).
`scripts/fetch_vendor_assets.py` uses `generate.py` in this directory as its presence marker.

## Retained from upstream

| Path | Why |
| --- | --- |
| `generate.py` | Entry point loaded by `arrietty.training.muse_decode`; defines the `MuCodec` class |
| `model.py` | Imported by `generate.py`; core codec/flow model |
| `models/` | `transformer_2d_flow.py` + `attention.py`, imported by `model.py` |
| `libs/` | `rvq/descript_quantize3.py` residual vector quantizer, imported by `model.py` |
| `tools/` | `get_melvaehifigan48k.py` and `torch_tools.py`, imported by `generate.py` / `model.py`; also the directory that holds the downloaded `audioldm_48k.pth` |
| `muq_dev/` | `test.py` (MuQ loader) and the `muq_fairseq` package it pulls in; also the directory that holds the downloaded `muq.pt` |
| `configs/` | `models/transformer2D.json` read at load time; `scheduler/` model-config JSON kept as a small runtime config folder |
| `requirements.txt` | Documents the upstream dependency set; the Arrietty `muse-decoder` extra in `pyproject.toml` mirrors it |
| `LICENSE`, `LICENSE_weights` | Legally required |
| `.gitignore`, `.gitattributes` | Upstream ignore/LFS rules that keep the (gitignored) weight files out of the repo |

## Trimmed from this snapshot

- **Docs:** top-level README. The retained presence marker is `generate.py`.

- **Sample media / generated output:** `test_wav/` (22 MB sample input WAV), `reconstructed/` (95 MB reconstructed output WAV).

Nothing else was removed: the upstream tree carries no docs, notebooks, demos, CI, Docker,
packaging or test directories.

Users who need the removed files should fetch the upstream repository at the pinned revision above.

## Arrietty modifications

None beyond this notice and the trim recorded above.

The following redistributed files use neutral descriptions of current behavior and omit identified inactive comments; executable behavior is unchanged: `models/transformer_2d_flow.py`.
