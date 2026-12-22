# Ming-omni-tts (vendored subset)

- Code: https://github.com/inclusionAI/Ming-omni-tts at commit `200a1562e33492e786c23174985bb14f8e012cc6`
  (2026-02-26), MIT (`LICENSE`, Copyright (c) 2025 inclusionAI). `LEGAL.md` only states that Chinese code comments govern.
- Weights (not vendored): `inclusionAI/Ming-omni-tts-0.5B` at revision `9154772e7fbc585907b6237e3190790676f28975`,
  card licence Apache-2.0, ungated. `model.safetensors` 3,231,324,920 bytes, sha256
  `987df9fa037d16b168da9bdf0845c87f06a58c1601d31a1585d7b9ab3b24eb2e` (all eight fetched files are pinned in
  `src/arrietty/assets/ming_omni_tts.py`). The same card terms cover `inclusionAI/Ming-omni-tts-tokenizer-12Hz`
  (`ee75c60e0c86c0d39e7bf55516eed991b39548a1`, Apache-2.0) and `inclusionAI/Ming-omni-tts-16.8B-A3B`
  (`2efcd28d04f83b1bd471af639b4210c9ecf2cd33`, Apache-2.0, 8 shards / 35.8 GB; not integrated).

## Components and their terms

| Component | What it is | Terms |
|---|---|---|
| LLM | Qwen2.5-0.5B (`Qwen2ForCausalLM`, 494.0 M parameters; comment in `modeling_bailingmm.py`) | Apache-2.0 (`Qwen/Qwen2.5-0.5B` card) |
| Audio tokenizer / codec | 12.5 Hz continuous VAE, two 24-layer Qwen2 backbones + ISTFT head (780.4 M), upstream's own | Apache-2.0 (both model cards) |
| Vocoder | none separate: the VAE decoder's ISTFT head renders 44.1 kHz | as above |
| Flow head, aggregator, stop head | 8-layer DiT (103.1 M), 8-layer aggregator (101.7 M), linear stop head | Apache-2.0 (in `model.safetensors`) |
| Speaker network | `campplus.onnx` (voice cloning only) | not fetched |

Nothing GPL is vendored. The MoE model (`modeling_bailing_moe.py`), the remote tokenizer code, the text normaliser and the
speaker extractor are not vendored.

## Files (unmodified; sha256 of LF-normalised bytes, byte size)

| File | sha256 | bytes |
|---|---|---|
| `LICENSE` | `2872f1918dfc04fdeb7f5d66d8d1b773594c9375e7c8f7bda39780bb97ad4fba` | 1067 |
| `modeling_bailingmm.py` | `44288a5625eb07c12579808530b4a159f6bfc1686c9f8031a88497b12fc03428` | 23833 |
| `configuration_bailingmm.py` | `38ac3820222d3bc5f7e1d6127f6a744d7bfa0cfc49bfd59f5342f35d4f7fdf10` | 1659 |
| `cookbooks/test.py` | `cac9f27df2826d3ca372bcfcef6a874e45e3291ff6320e0a93535283d878b9b7` | 16023 |
| `fm/CFM.py` | `df176142bc91d43d18971f8a53f471ff1ed5a8e0e0afb99c14ea63332782e554` | 4282 |
| `fm/dit.py` | `3360d12767b000ab7dfafadaa789581b0457f994f455d5f8d2a83e07cd2da8b7` | 5568 |
| `fm/flowloss.py` | `40b38cdaa9c1197b8ae43d300154121f817e47b48096592d54fe05272f8ac60a` | 995 |
| `fm/modules.py` | `22463538f8d8d4a18d833a87123d69c391773845476516fe6f5674b97871f92c` | 4792 |
| `audio_tokenizer/audio_encoder.py` | `ba074748a1ee3feb1c948e09cbdc2b597b069689f5aa4b9e31a18c5a176aa088` | 4691 |
| `audio_tokenizer/configuration_audio_vae.py` | `9d4f25c6a14310fc00ba3e84aaadcda8be5e8de5a67a39afda674fd54ed44702` | 1182 |
| `audio_tokenizer/istft.py` | `c044c15b3e18456100120fe61599bd994136864779668e34f9318ba3f8edde2a` | 7731 |
| `audio_tokenizer/modeling_audio_vae.py` | `b38a5f4854f5796fea5b7de77a3d19aa0f4af33ff599df3cbd14529c27d0e9e0` | 5931 |
| `audio_tokenizer/vae_modules.py` | `8a84286e17fc8dfa95a0320d86b5e2a446b798be66309aaaeb70e2b0681cb831` | 7825 |

`modeling_bailingmm.py`, `configuration_bailingmm.py` and `cookbooks/test.py` are kept as the reference the runtime
restates; `fm/` and `audio_tokenizer/` are imported as shipped (package `_ming_omni_tts_vendor`).

## How it runs in Arrietty, and why

- `modeling_bailingmm.py` is not importable on Transformers 5.12: it imports `modeling_bailing_moe.py`, which needs
  `transformers.utils.import_utils.is_torch_fx_available` (removed). The dense container is restated with the same
  attribute names, so the checkpoint loads strictly: 1181 tensors in the file, 1181 in the model, none missing or
  unexpected (the tied `lm_head` is present in the file).
- `audio_encoder.py` raises `ImportError` at import without flash-attn, although `semantic_module_kwargs` is null in the
  released config and the class is never built; it is replaced by a stub module at import.
- Attention is SDPA instead of flash-attn 2 (the config asks for it; not installed). The VAE keeps its 64-frame sliding
  window (`layer_types` = sliding_attention). Log-mel L1 of VAE reconstructions on four synthetic 8 s clips:
  1.28 / 0.72 / 0.60 / 1.64 against 5.95 / 2.77 / 0.98 / 2.12 for the same latents shuffled in time.
- Decoding is one pass (`use_cache=False`), upstream's commented non-streaming alternative.
- Modules are built on the device and then loaded, never meta-initialised: 11 rotary/window buffers, 3 of them in the
  checkpoint, all non-zero.
- Tokenizer: `Qwen2Tokenizer` directly; `AutoTokenizer` stops at an interactive remote-code prompt because config.json
  carries `auto_map`. Token ids equal the raw `tokenizers` encoding on the pieces checked.
- Upstream quirks kept, not fixed: `CFM.sample` with `cfg_scale < 1e-5` calls the DiT with wrong keyword names, and with
  `cfg_scale == 1` chunks an unduplicated batch; both values are rejected by the config.
