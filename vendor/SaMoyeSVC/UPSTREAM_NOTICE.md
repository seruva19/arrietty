# SaMoye-SVC — upstream notice

- Upstream: <https://github.com/CarlWangChina/SaMoye-SVC> at `9dd578fc5a72e2c4b4f7ea815063b092969ffea3`
- Model repository: `karl-wang/SaMoyeSVC` at `61daa72183fa6eda5a166da37045228e0b7e1481`
- Paper: “AI-Assisted Human-Pet Artistic Musical Co-Creation for Wellness Therapy,” IJCAI 2025, DOI 10.24963/ijcai.2025/1135

## Terms

The retained `SaMoye-Model/` code ships an MIT license naming Copyright (c) 2023 PlayVoice. Included VITS and Whisper code is MIT; BigVGAN code is MIT, with Apache-2.0 and MIT component notices under `vits_decoder/alias/`. The speaker encoder originates from Mozilla TTS, which is MPL-2.0. License files and copyright notices remain with their components.

The SaMoye model card has an MIT tag but does not state the 1,700-hour training-data terms. The checkpoint descends from a PlayVoice pretrain and a speaker-encoder checkpoint whose own weight terms were not stated. This unresolved lineage makes use conditional despite the model-card tag. The separate speaker checkpoint is not downloaded; Arrietty uses the trained speaker tensors embedded in the SaMoye checkpoint.

| Provisioned asset | Bytes | SHA-256 | Terms |
| --- | ---: | --- | --- |
| `sovits_spk_1700h_0020.pt` | 751,080,785 | `d289eb37557920775a0add1fe1bf9f7678ac63775218c6a4e6a6a798965e5818` | MIT model-card tag; lineage caveat above |
| `large-v2.pt` | 3,086,999,982 | `81f7c96c852ee8fc832187b0132e569d6c3065a3252ed18e56effd0b6a73e524` | OpenAI Whisper, MIT |
| `hubert-soft-0d54a1f4.pt` | 378,435,957 | `e82e7d079df05fe3aa535f6f7d42d309bdae1d2a53324e2b2386c56721f4f649` | bshall/hubert, MIT |
| `torchcrepe==0.0.23` `assets/full.pth` | 88,991,291 | `133225604dedd2e4005f8bbd1bd0a2ec073ba8b7a6cd31ff6d5edbbfa3539986` | torchcrepe, MIT |

All assets are pinned by revision, size and digest before weights-only parsing. Arrietty retains the model, discriminator, feature extractors and speaker encoder modules required for training and conversion. Retrieval, VAD, upstream CLI scripts and the unlicensed standalone speaker checkpoint are not included in the runtime path.

The following redistributed files retain current behavior, limitations and attribution while using neutral comment or documentation wording and omitting identified inactive expressions: `speaker/utils/coqpit.py`.
