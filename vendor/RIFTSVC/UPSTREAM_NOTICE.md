# RIFT-SVC v3 - vendored source

Upstream: https://github.com/Pur1zumu/RIFT-SVC at `c03fa5940fb8edc32bd43be41eb2655fd8a93deb` (2025-11-10, "Merge commit
'5982207b...'", the `main` head when vendored). Pre-trained DiTs: `Pur1zumu/RIFT-SVC-pretrained` at
`3d36746284a392c50a3027d69310eabf3640175f`; bundled feature and vocoder weights: `Pur1zumu/RIFT-SVC-modules` at
`03c1662ba24a76fa3a653c33bc983ce6422620b4`.

## Terms

The repository's `LICENSE` is **CC BY-NC-SA 4.0** (GitHub reports it as "Other"), and both Hugging Face repositories are
tagged `cc-by-nc-sa-4.0` in their model-card YAML. The files here are redistributed unmodified under that licence, with
this notice; anything built from them shares alike, and no use may be commercial. The weights used with them carry their
own terms, recorded in `src/arrietty/assets/rift_svc.py`:

| Component | Source | Terms |
| --- | --- | --- |
| DiT 512-8 / 768-12 / 1024-16 | `RIFT-SVC-pretrained` | CC BY-NC-SA 4.0 (model card) |
| NSF-HiFiGAN 44.1 kHz hop 512, 2024.02 | OpenVPI, bundled in `RIFT-SVC-modules` | CC BY-NC-SA 4.0 (its `NOTICE.txt`, kept beside the weights) |
| ContentVec | `lengyue233/content-vec-best` (MIT), byte-identical to the bundled copy (sha256 `d8dd400e...4854e`) | MIT |
| RMVPE (upstream's pitch) | bundled in `RIFT-SVC-modules`, from a repository with no licence | **not used**; harvest or CREPE instead |

Every RIFT-SVC run is therefore non-commercial.

## What is here

Only the modules the model, its features and its vocoder need, and the slicer inference uses:

| File | sha256 |
| --- | --- |
| `LICENSE` | `047d2259741a3ebb30d8c8a43d4ba79b5b229a069acd1d2bea49f22b297d8e98` |
| `slicer.py` | `ab8aeadcd89430b9d7abe378f9454d88c48da9fcc92797d1aeb9bd407acb6230` |
| `config/finetune.yaml` | `a8aad145c884b1809d88fb5b8f9d476b8fad4ad86fd8afd439e08cfaf5db0a08` |
| `config/model/dit-base.yaml` | `6a10caccb0c7d29d1fb32663acbf7ba41681df93c5c35e8b512022755622159c` |
| `config/model/dit-512-8.yaml` | `55d9b969592fd625c1580a0f762587b9ad70379c16d6239d821a4132df60f23b` |
| `config/model/dit-768-12.yaml` | `06a1a2b60f358bbc1f058421407595b1b3a4e0e09c5efeba9a582b03479f2cfd` |
| `config/model/dit-1024-16.yaml` | `cb9cd4f5bb25e76d993231e9cd7fc6c18c53b9a503d0c1c69d101b3fbb63cf04` |
| `rift_svc/__init__.py` | `69acaff62ac58f2dba4e18739979548ec8c7418044d6e9bc2fd284c8448f0a0b` |
| `rift_svc/dit.py` | `baab03997c650cee91174558cfce053b005d3aafa0c6f91b8c9b5d0202be53cc` |
| `rift_svc/rf.py` | `d4785bd3ad73276b08ee623ebf902ac52db4ebd6151e38fd8dd9d08b456c835e` |
| `rift_svc/modules.py` | `10ba9d8750fbd15dc1bf548a4cab198ce50a3e78296c2c13d05944598da584d7` |
| `rift_svc/utils.py` | `4d44f132dcd8dcebaffdc87e181b2dea6fc5758de732aed56a4c8e23753b72dd` |
| `rift_svc/feature_extractors.py` | `ace9a8584f64d0a7dff9544724eee03c866c401e86631cd13fe56c85fef73394` |
| `rift_svc/nsf_hifigan/__init__.py` | `e51c227315961e6a3aafd7f9365ab286434e91682651df8be6dbd70b0dc6ccca` |
| `rift_svc/nsf_hifigan/env.py` | `f80cafc2f5b7b4491241f72e6a64744d90f4a95562e42a9eabe575fad3a35229` |
| `rift_svc/nsf_hifigan/models.py` | `475187f7449f3f3443acbd125b84573d6ff92eca8d458b044c5ca5723a91183d` |
| `rift_svc/nsf_hifigan/nvSTFT.py` | `b2c690956c40842f19f714feb8ce202a27ae939d89ecc0e5d4e7f1b7d2f4e897` |
| `rift_svc/nsf_hifigan/utils.py` | `13cfad77e041f12b73d3abf187dd0c83bf3f6c2485fb7ae0be78a1f7ba1a310d` |
| `rift_svc/nsf_hifigan/vocoder.py` | `9fbae9c3437ca69cc86319fa7cc1e9c874b4dec92be9a4e12f7ce6920d8d33e3` |

`rift_svc/__init__.py` is kept for completeness but never executed (see 2 below).

## Pinned weights

| File | Bytes | sha256 |
| --- | --- | --- |
| `pretrain-v3_dit-512-8.ckpt` | 160,782,474 | `ecca53ead07e438291c2732edfdd87b2cdfdfef5f64bc624fc219a149c9d6286` |
| `pretrain-v3_dit-768-12.ckpt` | 529,605,790 | `c9df86597768413287895c2f515728babe0623b0d1fa8c414bcc785030b60d87` |
| `pretrain-v3_dit-1024-16.ckpt` | 1,241,641,474 | `c09778a8c0a455ad3357cb2e0b94f9db82caf101627684acfa6f568fb766e8f9` |
| `nsf_hifigan_44.1k_hop512_128bin_2024.02/model.ckpt` | 56,816,642 | `6512580252c2675b46d7d81845d33223c2450cc5d6590afd83f6e21319d47fe8` |
| `nsf_hifigan_44.1k_hop512_128bin_2024.02/config.json` | 569 | `3500d9a23b81d69b1204bcd699aea501c528c7d232e905afbbc39a3db6089220` |
| `nsf_hifigan_44.1k_hop512_128bin_2024.02/NOTICE.txt` | 3,725 | `31005a94c1e591d3a09dd0702bc21082b2aaa2f36d3689fe248a651cdd83ebf6` |
| `content-vec-best/pytorch_model.bin` | 378,342,945 | `d8dd400e054ddf4e6be75dab5a2549db748cc99e756a097c496c099f65a4854e` |
| `content-vec-best/config.json` | 1,388 | `2ddde063b795d38d9051a7215a092fecf4cfe148b54251e38de51d88d356898b` |
| `rmvpe/model.pt` (reference only, not provisioned) | 368,492,925 | `19dc1809cf4cdb0a18db93441816bc327e14e5644b72eeaae5220560c6736fe2` |

All sizes and digests match the LFS metadata the Hugging Face API reports for the pinned revisions.

## Integration requirements

The released DiT checkpoints omit the speaker embedding table by design; fine-tuning creates
speaker rows while retaining the published null-speaker embedding. The runtime imports only
the required modules, avoiding optional `wandb`, GPL `parselmouth`, and RMVPE paths. Harvest or
CREPE supplies pitch. Training interleaves ContentVec features at twice the inference frame
rate as upstream does, and inference preserves the published flow-guidance and NSF-HiFiGAN
contracts.

## Not vendored

`lightning_module.py`, `dataset.py`, `optim.py` (schedule-free AdamW is not a dependency), `metrics.py`, `rmvpe/`, the
`scripts/` feature preparation, `train.py`, `infer.py`, `gui_infer.py`, and the Hydra configs other than the model and
fine-tune ones. Arrietty restates preprocessing, the training loop, the optimiser groups and inference around these
modules.

## Arrietty modifications

None to these files.
