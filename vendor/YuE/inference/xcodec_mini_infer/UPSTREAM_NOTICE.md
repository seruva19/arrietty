# Upstream notice — xcodec_mini_infer

- **Source:** https://huggingface.co/m-a-p/xcodec_mini_infer
- **Pinned revision:** `fe781a67815ab47b4a3a5fce1e8d0a692da7e4e5`
- **License declared by the upstream model repository:** Apache License 2.0
- **Embedded third-party notice:** `RepCodec/LICENSE` is retained byte-for-byte.

This directory retains the Python runtime implementation and its YAML/JSON
model configuration. The bundled `final_ckpt/config.yaml` is an Arrietty
runtime-only reduction of the Apache-2.0 upstream file: it preserves the exact
`generator` model settings consumed by inference and omits unused training,
optimizer, discriminator, history, and private machine-path fields. Training
examples, cached bytecode, and all model weights are omitted. Runtime
provisioning must download only these model-data files at the pinned revision:

- `final_ckpt/ckpt_00360000.pth`
- `decoders/decoder_131000.pth`
- `decoders/decoder_151000.pth`
- `semantic_ckpts/hf_1_325000/pytorch_model.bin`

The corresponding configuration files are bundled here, so no executable code
is fetched when a user provisions YuE model assets.

Arrietty removes inactive machine-local model alternatives and standalone debug
harnesses. The vocoder and SoundStream resolve the listed checkpoint, decoder,
configuration and semantic-model defaults relative to this directory while
retaining explicit CLI overrides.

`vocoder.py` and `models/soundstream_hubert_new.py` omit inactive alternative imports, parameters and processing expressions; active model and filename handling behavior is unchanged.

The Snake activation comment in `descriptaudiocodec/dac/nn/layers.py` describes its
TorchScript implementation without a measured speed comparison; executable code is unchanged.
