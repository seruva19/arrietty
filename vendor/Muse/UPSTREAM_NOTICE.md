# Upstream notice — Muse

- **Upstream project:** Muse — https://github.com/yuhui1038/Muse
- **Pinned revision:** `dbc22f83eac3e3e3a6bd44eba2e1c774588c5ff1`
  (recorded in `src/arrietty/assets/vendor.py` `VENDOR_SOURCES["muse"]`)
- **Snapshot date:** 2026-09-05
- **License:** MIT License — retained at `vendor/Muse/LICENSE`
  (Copyright (c) 2026 yuhui1038). No embedded third-party license directories
  exist in this snapshot; the only per-file license header in the upstream tree
  (an Apache-2.0 header in `baseline_generate/diffrhythm2/inference.py`) was
  part of a paper-baseline script that is not retained here.

This directory is a trimmed static snapshot of the upstream project, committed
so the Arrietty `muse` backend works without a separate clone step. All code
here belongs to its original authors; see the upstream repository for the
authoritative source, issues, and updates.

The Muse decoder (MuCodec, https://github.com/tencent-ailab/MuCodec) is a
separate vendored tree at `vendor/MuCodec`; its weights are CC-BY-NC-4.0.

## Retained from upstream

| Path | Why it stays |
| --- | --- |
| `LICENSE` | MIT license text — legally required. |
| `train/train.sh` | Presence marker for the vendor contract in `src/arrietty/vendor_contracts.py` (`VendorContract("Muse", ("train/train.sh",))`), checked by `runtime_prepare.validate_vendor_repo`; also the upstream reference ms-swift launch recipe. |
| `train/encode_audio.py` | Upstream MuCodec audio→token encoder used to build the `<AUDIO_n>` messages JSONL that Arrietty's Muse trainer consumes. |
| `infer/batch_multi_generate.py`, `infer/decode_audio.py` | Upstream reference generation/decoding implementation that Arrietty's `muse_infer.py` / `muse_decode.py` mirror; kept as modifiable upstream code. |
| `requirements_mucodec.txt`, `requirements_data_eval.txt` | Upstream dependency sets, cited when reconciling the `muse` / `muse-decoder` extras in `pyproject.toml`. |

Arrietty does not put this directory on `sys.path` and imports no module from
it. It is used as the training run's working directory (`trainer.vendor_repo`)
and as the presence-marker root above; the trainer, sampler, and MuCodec decode
entry points live in `src/arrietty/training/muse_train.py`,
`muse_infer.py`, and `muse_decode.py`.

## Trimmed from this snapshot

Users who need any of the following should fetch the upstream repository at the
pinned revision above.

- **Docs:** `train/README.md`, `infer/README.md` — upstream usage guides.
- **Media/assets:** `assets/` (`intro.jpg` project banner).
- **Demo media and sample outputs:** `examples/` (`muse_outputs/*.mp3`,
  `train_inputs/*.mp3` and their JSONL manifests, ~35 MB).
- **Demo/eval datasets:** `train/train_demo.jsonl`, `train/val.jsonl` (~70 MB of
  demo token data referenced only by `train.sh`), `infer/test.jsonl`.
- **Paper data-construction pipeline:** `data_pipeline/` (lyrics generation and
  filtering, metadata processing, third-party music-generation API drivers).
- **Paper evaluation pipeline:** `eval_pipeline/` (transcription, PER, MuLan-T,
  AudioBox and SongEval scoring, ground-truth lyric corpora, shell drivers).
- **Baseline generation for other systems:** `baseline_generate/` (ACE-Step,
  DiffRhythm2, LeVo, Mureka, Suno, YuE comparison scripts).
- **Build artifacts:** all `__pycache__/` directories and `*.pyc` files.

No model weights (`*.pt`, `*.pth`, `*.ckpt`, `*.safetensors`, `*.bin`, `*.onnx`)
were present in this snapshot.

## Arrietty modifications

None beyond this notice and the trim recorded above. The retained upstream files correspond to the pinned revision.
