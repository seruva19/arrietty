# Upstream notice — SongBloom

- **Upstream project:** SongBloom (author "CypressYang", Copyright (C) 2025 Tencent).
  The upstream README ships **no `git clone` URL**. The published artefacts it
  links to are the model card https://huggingface.co/CypressYang/SongBloom and
  the demo page https://cypress-yang.github.io/SongBloom_demo. A source URL is
  not established by the retained provenance.
- **Pinned revision:** Unknown. This snapshot has no `.git` directory, and
  `src/arrietty/assets/vendor.py` records no `VENDOR_SOURCES` entry for
  `songbloom`, so no authoritative repository and commit exist for it. The
  snapshot date below is not an immutable revision identifier.
- **Snapshot date:** 2026-09-05 (date of the trim recorded below; the original
  import into this repository was recorded as 2026-07-06).
- **License:** custom "License Terms of SongBloom" — full text retained at
  [`LICENSE`](LICENSE) in this directory.
- **Embedded third-party license copies:** [`LICENSES/LICENSE_XTRANSFORMERS.txt`](LICENSES/LICENSE_XTRANSFORMERS.txt)
  and [`LICENSES/LICENSE_NVIDIA.txt`](LICENSES/LICENSE_NVIDIA.txt) (see the map below).

This directory is a static snapshot of the upstream project's source code. All
code here is the property of its original authors (Tencent / CypressYang) and is
included in this repository purely for convenience, so that the arrietty
training backend works without a separate clone step.

> **License caveat (review before public/commercial use).** The SongBloom
> license grants the right to copy, modify, publish, distribute and sublicense
> the software, **but restricts usage to academic purposes only** and explicitly
> forbids "any commercial or production purposes under any circumstances."
> Redistribution of the source is permitted; commercial/production use is not.

## Embedded third-party code and license copies

The snapshot also contains code adapted from NVIDIA BigVGAN and copied from
x-transformers. Their MIT license texts are preserved under `LICENSES/` as the
corresponding source headers require. The map below records which copied path
each retained text applies to, quoting the header that names it.

| Component | Copied or adapted location | License copy | Source header that requires it |
| --- | --- | --- | --- |
| x-transformers (Phil Wang / lucidrains), MIT | `SongBloom/models/transformer.py` | [`LICENSES/LICENSE_XTRANSFORMERS.txt`](LICENSES/LICENSE_XTRANSFORMERS.txt) | line 37: "Copied and modified from `https://github.com/lucidrains/x-transformers/blob/main/x_transformers/attend.py` under MIT License"; line 38 names the license file. |
| NVIDIA BigVGAN (Snake activation), MIT | `SongBloom/models/vae_frontend/autoencoders.py` | [`LICENSES/LICENSE_NVIDIA.txt`](LICENSES/LICENSE_NVIDIA.txt) | line 47: "Adapted from `https://github.com/NVIDIA/BigVGAN/blob/main/activations.py` under MIT license"; line 48 names the license file. |

The headers name upstream `main` branches rather than pinned commits, so the
exact x-transformers and BigVGAN revisions these files were taken from cannot be
recovered from this snapshot. The same two texts also ship with the copied
subset under `src/arrietty/vendors/songbloom/LICENSES/`.

The Carnegie Mellon Pronouncing Dictionary shipped under
`SongBloom/g2p/cn_zh_g2p/nltk_data/corpora/cmudict/` keeps its own upstream
`README` (copyright and terms for the corpus); it is data attribution, not
project documentation, and is retained for that reason.

The separately provided legacy NLTK averaged-perceptron model has SHA-256
`25a5a19c7ced7b2bac3831da5bc0afcc2c34e5dd01cd4f361bb799949a696238`.
The local `SongBloom/g2p/cn_zh_g2p/safe_pos.py` loader verifies that digest,
loads the primitive `(weights, tagdict, classes)`
tuple with a restricted unpickler that permits only the required `set`
constructor, validates its schema, and attaches it to
`PerceptronTagger(load=False)`. This avoids implicit resource lookup and
general pickle loading while retaining the supplied model.

## Retained from upstream

| Retained path | Why |
| --- | --- |
| `LICENSE` | Legally required: the SongBloom license terms. |
| `LICENSES/` | Legally required: MIT texts for the embedded x-transformers and NVIDIA BigVGAN code, cited by the headers of the retained sources. |
| `SongBloom/` | The importable package. `scripts/probe_unified_vendors.py` puts `vendor/SongBloom` on `sys.path` and imports `SongBloom.models.transformer`; the same tree is the origin of the runtime subset copied to `src/arrietty/vendors/songbloom`. Kept whole (models, `g2p`, and the G2P data files: `*.rep` dictionaries, `engdict_cache.pickle`, `opencpop-strict.txt`, and `nltk_data/`, which upstream's `set_env.sh` points `NLTK_DATA` at). |
| `infer.py`, `normalize_lyrics.py` | Upstream's reference entry point and its lyric-normalisation helper; both import the retained package and document the expected call path. |
| `set_env.sh` | Records the `PYTHONPATH` and `NLTK_DATA` values the package expects. |
| `requirements.txt` | Documents the upstream dependency set that the `songbloom` extra in `pyproject.toml` mirrors. |
| `.gitignore` | Upstream ignore rules; keeps build litter (`__pycache__`, `cache/`, `output/`) out of the snapshot. |

Arrietty's SongBloom training and inference run against the copied package
subset under `src/arrietty/vendors/songbloom` (`arrietty.training.songbloom*`),
not against this directory; `src/arrietty/vendor_contracts.py` declares no
required files for `songbloom`, so nothing here is a presence marker.

## Trimmed from this snapshot

| Trimmed path | Group | Why |
| --- | --- | --- |
| `README.md` | docs | Project documentation; no code path reads it. |
| `docs/` (`architecture.png`, `icon.png`, `lyric_format.md`) | docs/media | README diagram, project logo, and a prose format description. |
| `example/` (`test.jsonl`, `test_240s.jsonl`, `test.wav`) | demo data/media | Upstream demo inputs and a 3.7 MB sample audio clip; Arrietty never reads them. |
| `infer.sh` | demos | Two-line demo invocation whose only purpose was to run `infer.py` against the removed `example/` inputs. |
| `SongBloom/g2p/cn_zh_g2p/zh_normalization/README.md` | docs | Prose table of normalisation examples for the vendored Chinese text-normalisation code. |

Users who need any of the above should fetch the upstream repository at the
pinned revision — which, for this project, means the upstream distribution
identified above, since no source repository and commit could be confirmed.

## Arrietty modifications

The local `SongBloom/g2p/cn_zh_g2p/safe_pos.py` helper supplies the restricted,
digest-verified POS-model loader described above. The retained `english.py`
imports its `pos_tag` function and loads pronunciation dictionaries through a
restricted unpickler with schema validation. These integration changes are in
addition to this notice and the recorded trim. Without an authoritative source
commit, a complete file-level diff against upstream cannot be established.

The following redistributed files retain current behavior, limitations and attribution while using neutral comment or documentation wording and omitting identified inactive expressions: `SongBloom/models/musicldm/inference/sampling.py`.
