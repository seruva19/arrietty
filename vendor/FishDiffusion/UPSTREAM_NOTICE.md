# Fish Diffusion — upstream notice

- Upstream: <https://github.com/fishaudio/fish-diffusion>
- Release: `v2.0.0`, revision `3201bd67234a6c29348ec62c3f367961d33a46fc`
- Vendored code license at that revision: Apache-2.0, Copyright 2023 Fish Audio (`LICENSE`)

Later revisions used different licenses; the vendored snapshot remains governed by the license shipped with `v2.0.0`. Current upstream terms also request project attribution, disclosure that generated audio is AI-generated, and user authorization for datasets.

## Model terms and integrity

The `content-vec-pretrained-v1.ckpt` release notes specify CC BY-NC-SA 4.0. Its embedded NSF-HiFiGAN is also released under CC BY-NC-SA 4.0. Runs and derivative adapters using these weights are therefore noncommercial and share-alike.

| Asset | Bytes | Integrity | Terms |
| --- | ---: | --- | --- |
| `content-vec-pretrained-v1.ckpt` | 717,992,725 | SHA-256 `ce07abbdd8c1dce26124e8ae867aebe342f05956d513f3a7f236ed3128faf334`; release MD5 `64034133bdf05910210f2f08cbda65c6` | CC BY-NC-SA 4.0 |
| `lengyue233/content-vec-best` `pytorch_model.bin` at `ab04aa7067b99ee05cc82499bc64916b980a1967` | 378,342,945 | SHA-256 `d8dd400e054ddf4e6be75dab5a2549db748cc99e756a097c496c099f65a4854e` | MIT |

The backend uses the checkpoint’s embedded `nsf_hifigan-beta-v2-epoch-434` vocoder and the first nine layers of the pinned Transformers ContentVec port. PyWorld Harvest replaces the GPL Praat/Parselmouth pitch extractor, which is not vendored or required. Fairseq, Demucs and the upstream Lightning wrapper are not runtime dependencies.

Vendored modules are unmodified reference copies from the pinned release. The attached `svc_content_vec_finetune.py` is the release asset. Arrietty loads checkpoint content through a weights-only boundary and supplies its own training and conversion loop.
