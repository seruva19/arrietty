# Prompt-Singer — upstream notice

Source: https://github.com/cyanbx/Prompt-Singer at commit
`14816cda5aae948cf0f84bd9f5b19b7189154666`, MIT, Copyright (c) 2024 Yongqi
Wang. Weights come from https://huggingface.co/Cyanbox/Prompt-Singer at revision
`4a9ad215081865e168df26ea4a54cc78e87378a6`; the model card labels them MIT.
Asset sizes and SHA-256 digests are pinned in the Arrietty asset manifest.

The vendored vocoder code derives from BigVGAN and HiFi-GAN under MIT, Snake
under MIT, and alias-free-torch under Apache-2.0 with a Julius component under
MIT. Their notices are retained in `incl_licenses/`. Codec functionality uses
the separately installed `encodec==0.1.1` package under MIT.

The released model was trained with Mandarin singing corpora including
M4Singer, OpenSinger, Opencpop, and PopCS; some of those datasets have research
or noncommercial terms. The checkpoint model card nevertheless labels the
weights MIT. This unresolved training-data provenance remains subject to review.

The authors prohibit generating a person's singing without that person's
consent.

This directory contains the acoustic transformer, data tables, and vocoder
subset used by the backend. Arrietty supplies its own data preparation,
checkpoint conversion, training, and generation integration. Unlicensed
AcademiCodec and UniAudio wrapper code is not vendored.
