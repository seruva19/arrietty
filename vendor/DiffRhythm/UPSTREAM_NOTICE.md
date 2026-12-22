# Upstream notice - DiffRhythm

- **Project:** DiffRhythm (ASLP-lab)
- **Upstream URL:** https://github.com/ASLP-lab/DiffRhythm
- **Pinned revision:** `28ad63c0f096fe2ee258bcabbcf081d5d9366afd`
  (matches `VENDOR_SOURCES["diffrhythm"]` in `src/arrietty/assets/vendor.py`)
- **Snapshot date:** 2026-09-05
- **License:** Apache License 2.0 - retained at `LICENSE.md`.
  Embedded third-party code carries its own terms and is retained in place:
  - `g2p/` is derived from [Amphion](https://github.com/open-mmlab/Amphion) and is
    MIT-licensed per the per-file headers in `g2p/g2p/*.py` and `g2p/utils/*.py`.
  - `thirdparty/LangSegment/` is vendored by upstream from the LangSegment project
    (MIT); its per-file header refers to the upstream project's LICENSE file.

## Retained from upstream

| Path | Why |
| --- | --- |
| `LICENSE.md` | Apache-2.0 text; legally required. |
| `model/` | `from model.cfm import CFM` / `from model.dit import DiT` in `arrietty.training.diffrhythm_runtime`; kept whole because `model/__init__.py` also pulls in `model.trainer`, `model.modules` and `model.utils`. |
| `infer/infer_utils.py` | `CNENTokenizer`, `load_checkpoint`, `decode_audio`, `encode_audio`, `get_lrc_token`, `get_style_prompt`, `get_negative_style_prompt`, `normalize_audio`, `prepare_audio`, `vae_sample` are all imported by Arrietty's train and generate paths. |
| `infer/infer.py` | Upstream reference inference module living in the same namespace package; kept because it is upstream code rather than a demo asset. |
| `infer/example/vocal.npy` | Opened at runtime by `get_negative_style_prompt()` (hard-coded path `infer/example/vocal.npy`). |
| `g2p/` (`g2p/g2p/`, `g2p/utils/`, `g2p/sources/`) | `CNENTokenizer` opens `./g2p/g2p/vocab.json` and calls `g2p.g2p_generation.chn_eng_g2p`; that import chain loads `g2p/utils/mls_en.json`, `g2p/sources/chinese_lexicon.txt`, `g2p/sources/pinyin_2_bpmf.txt`, `g2p/sources/bpmf_2_pinyin.txt` and the retained `g2p/sources/g2p_chinese_model/` resources (`polychar.txt`, `polydict.json`, `polydict_r.json`, `config.json`, `vocab.txt`) at module import time. The separately downloaded ONNX model is described below. |
| `thirdparty/LangSegment/` | Imported by `g2p/g2p/__init__.py` (`from thirdparty.LangSegment import LangSegment`). |
| `dataset/dataset.py` | Imported transitively via `model/__init__.py` -> `model/trainer.py` -> `from dataset.dataset import DiffusionDataset`. |
| `config/diffrhythm-1b.json` | Read by `load_diffrhythm()` to build the DiT/CFM model. |
| `config/default.ini`, `config/accelerate_config.yaml` | Configuration consumed by the retained `train/train.py`. |
| `train/train.py` | Upstream training entry point over the retained `model/` package. |
| `requirements.txt` | Documents the upstream dependency set cited by the Arrietty `diffrhythm` extra. |
| `.gitignore` | Upstream file, harmless. |

Presence marker: `scripts/fetch_vendor_assets.py` and
`src/arrietty/vendor_contracts.py` both check `model/cfm.py`; it is retained.

## Trimmed from this snapshot

- **Docs and media:** `Readme.md`, `src/` (project logo `DiffRhythm_logo.jpg`,
  `diffrhythm.jpg`, `ASLP.jpg`, `wechat_group.jpg`, `contact_person.jpg`,
  `contact.md`, `update_alert.md`).
- **Demo media / sample outputs:** `infer/example/*.mp3`, `infer/example/*.wav`,
  `infer/example/*.lrc`, `infer/example/music_prompt_keywords.json`,
  `infer/example/output/`, `infer/example/output-windows/`.
  (`infer/example/vocal.npy` is kept - it is a runtime input, not a sample.)
- **Sample dataset / cached tensors:** `dataset/latent/*.pt`, `dataset/lrc/*.pt`,
  `dataset/style/*.pt`, `dataset/train.scp`.
- **Shell launchers:** `scripts/infer_prompt_ref.sh|.bat`,
  `scripts/infer_wav_ref.sh|.bat`, `scripts/train.sh` (they only wrapped the
  deleted example media).
- **Packaging / container files:** `docker/Dockerfile`,
  `docker/docker-compose.yml`, `docker/requirements.txt`.

Users who need any of the removed material should fetch the upstream repository
at the pinned revision above.

The `poly_bert_model.onnx` tokenizer weight is downloaded separately from the
pinned upstream revision into the checkpoint directory. It is not bundled in
the source release; the text and configuration files listed above are retained.

## Arrietty modifications

- `thirdparty/LangSegment/LangSegment.py` accepts both the legacy
  `LanguageIdentifier.from_pickled_model` API and the current
  `LanguageIdentifier.from_model_file` API. Both paths load the dependency's
  `MODEL_FILE` with normalized probabilities; language segmentation behavior is
  otherwise unchanged.

`thirdparty/LangSegment/LangSegment.py` omits inactive alternative imports, punctuation replacement and retired commented function bodies; active loader and punctuation behavior are unchanged.
