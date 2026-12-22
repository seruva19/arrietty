# RVC (Retrieval-based Voice Conversion WebUI) — upstream notice

Source: https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI
at commit `81eed5e8f68b6bed1789f682fe78cdd324495afc`, MIT, Copyright (c) 2023
liujing04, 源文雨, and Ftps. The upstream Chinese notice retained in this
directory adds a user-responsibility clause.

Weights come from https://huggingface.co/lj1995/VoiceConversionWebUI at revision
`e6d0c1a17da07c33557852f9dfa2bd44cc75737d`. The model card is tagged MIT, but
the accompanying `使用需遵守的协议-LICENSE.txt`, retained as
`WEIGHTS_TERMS.txt`, states that the software is for research use only. Arrietty
therefore classifies every RVC run as noncommercial. Upstream does not identify
the pretrained model's training data.

ContentVec comes from https://huggingface.co/lengyue233/content-vec-best at
revision `ab04aa7067b99ee05cc82499bc64916b980a1967`, MIT. RMVPE has no identified
license and is not provisioned; Arrietty uses harvest or torchcrepe instead.
Praat and its GPL-3 binding are not used.

This directory contains an unmodified subset of the model, discriminator,
losses, and configurations. Arrietty supplies preprocessing, feature retrieval,
training, conversion, and safe checkpoint handling around these modules. Asset
sizes and SHA-256 digests are pinned by the corresponding asset manifest.
