# NotaGen — vendored upstream snapshot

- **Upstream project:** NotaGen
- **Upstream URL:** https://github.com/ElectricAlexis/NotaGen
- **Pinned revision:** `4553cd743b6b449732baf2a6cc58885fe853b11d`
  (recorded in `src/arrietty/assets/vendor.py`, `VENDOR_SOURCES["notagen"]`)
- **Snapshot date:** 2026-09-05
- **License:** MIT — retained at `vendor/NotaGen/LICENSE`. No embedded third-party
  license copies were present in the upstream tree.

## Retained from upstream

| Path | Why it stays |
| --- | --- |
| `LICENSE` | MIT license text; legally required. |
| `requirements.txt` | Documents the upstream dependency set that the Arrietty `notagen` extra mirrors (`transformers`, `abctoolkit`, `samplings`, …). |
| `finetune/utils.py` | The only upstream module Arrietty loads. `arrietty.training.notagen_runtime.upstream_context` imports it by file path and instantiates `NotaGenLMHeadModel` / `Patchilizer` from it. It is also the vendor presence marker (`finetune/utils.py`) checked by `src/arrietty/vendor_contracts.py` and `scripts/fetch_vendor_assets.py`. |
| `finetune/config.py` | Sibling module that `finetune/utils.py` does `from config import *` against when the file is used standalone. Arrietty substitutes a synthetic `config` module, but the upstream file is kept so the directory remains self-consistent. |
| `finetune/train-gen.py` | Upstream fine-tuning entry point that lives beside the kept utilities and imports them; kept so the retained package is not left half-complete. |

## Trimmed from this snapshot

- **Docs and media:** `README.md`, `notagen.png`, `data/README.md`, `gradio/README.md`,
  `gradio/illustration.png`, `gradio/illustration_online.png`.
- **Demos and notebooks:** `gradio/` (Gradio demo app, prompt list and its copy of the
  ABC tooling), `notebook/` (`demo.ipynb` and its helper).
- **Alternate upstream workflows Arrietty never runs:** `pretrain/` (pre-training loop),
  `RL/` (reinforcement-learning fine-tuning), `clamp2/` (CLaMP 2 feature extraction and
  statistics used only by the RL stage), `inference/` (standalone upstream inference
  script — Arrietty implements generation itself in `arrietty.training.notagen`),
  `data/` (ABC/MusicXML corpus preprocessing scripts).

No model weights, checkpoints, saved outputs, CI or Docker files were present in the
snapshot. Users who need any of the removed material should fetch the upstream
repository at the pinned revision above.

## Arrietty modifications

None beyond this notice and the trim recorded above.
