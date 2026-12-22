"""Text2Score's addition to NotaGen: a frozen text encoder and cross-attention.

The bar-level and character-level components use NotaGen's patchiliser and character
decoder, imported from `vendor/NotaGen` under MIT.

What Text2Score adds, and what this module implements, is the conditioning:

* the patch-level decoder is a `GPT2Model` built with `is_decoder = True` and
  `add_cross_attention = True`, so every layer gains a cross-attention block;
* a **frozen** `answerdotai/ModernBERT-base` encodes the plan, and its last hidden state
  is what those blocks attend to;
* a trainable `LayerNorm` sits between the two. Upstream's comment calls it the fix that
  stabilises training, and it is a parameter of the released checkpoint, so it is not
  optional decoration - a model built without it has a name the checkpoint expects and
  cannot supply.

This is written from the architecture rather than copied, because the Text2Score
repository carries no licence at all - see `text2score_assets` for the evidence.

**The encoder is frozen and must stay frozen.** Its parameters have `requires_grad =
False` upstream; a LoRA configuration that reached them would train a text encoder
against a handful of examples and destroy the embedding space the decoder was fitted to.
`ADAPTER_TARGETS` names only GPT-2's Conv1D layers, which ModernBERT does not have - it
calls its projections `Wqkv` and `Wo` - so the separation is structural rather than a
convention that has to be remembered.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForMaskedLM, GPT2Config, GPT2Model, PreTrainedModel

from arrietty.configs.text2score import (
    CHAR_NUM_LAYERS,
    HIDDEN_SIZE,
    PATCH_LENGTH,
    PATCH_NUM_LAYERS,
    PATCH_SIZE,
)

CHAR_VOCAB_SIZE = 128


def build_configs() -> tuple[GPT2Config, GPT2Config]:
    """The two `GPT2Config`s, at the size the weights filename records."""
    patch_config = GPT2Config(
        num_hidden_layers=PATCH_NUM_LAYERS,
        max_length=PATCH_LENGTH,
        max_position_embeddings=PATCH_LENGTH,
        n_embd=HIDDEN_SIZE,
        num_attention_heads=HIDDEN_SIZE // 64,
        vocab_size=1,
    )
    char_config = GPT2Config(
        num_hidden_layers=CHAR_NUM_LAYERS,
        max_length=PATCH_SIZE + 1,
        max_position_embeddings=PATCH_SIZE + 1,
        hidden_size=HIDDEN_SIZE,
        num_attention_heads=HIDDEN_SIZE // 64,
        vocab_size=CHAR_VOCAB_SIZE,
    )
    return patch_config, char_config


class PatchLevelEncoderDecoder(PreTrainedModel):
    """Bars conditioned on a plan, by cross-attention to a frozen text encoder."""

    def __init__(self, config: GPT2Config, text_encoder: str | Path) -> None:
        super().__init__(config)
        self.patch_embedding = torch.nn.Linear(PATCH_SIZE * CHAR_VOCAB_SIZE, config.n_embd)
        torch.nn.init.normal_(self.patch_embedding.weight, std=0.02)

        config.add_cross_attention = True
        config.is_decoder = True
        self.base = GPT2Model(config)

        self.patch_level_encoder = AutoModelForMaskedLM.from_pretrained(
            str(text_encoder), attn_implementation="sdpa"
        )
        # Frozen upstream, and frozen here. See the module docstring.
        for parameter in self.patch_level_encoder.parameters():
            parameter.requires_grad = False
        self.context_layernorm = torch.nn.LayerNorm(config.n_embd)

    def forward(self, plan: Any, patches: Any, masks: Any = None) -> Any:
        patches = torch.nn.functional.one_hot(
            patches, num_classes=CHAR_VOCAB_SIZE
        ).to(self.dtype)
        patches = patches.reshape(len(patches), -1, PATCH_SIZE * CHAR_VOCAB_SIZE)
        patches = self.patch_embedding(patches.to(self.device))

        # Kept out of autocast: the encoder is frozen, so its output is a fixed input to
        # everything downstream, and half precision there changes what the decoder sees
        # without changing anything it can learn to compensate with.
        with torch.amp.autocast("cuda", enabled=False):
            outputs = self.patch_level_encoder(
                input_ids=plan.to(torch.long), output_hidden_states=True
            )
            hidden = outputs.hidden_states[-1]

        hidden = self.context_layernorm(hidden).to(self.device)
        if masks is None:
            return self.base(inputs_embeds=patches, encoder_hidden_states=hidden)
        return self.base(
            inputs_embeds=patches, attention_mask=masks, encoder_hidden_states=hidden
        )


def build_model(upstream: Any, text_encoder: str | Path) -> Any:
    """The full model: Text2Score's conditioned patch level, NotaGen's character level.

    `upstream` is the vendored NotaGen module, which supplies `CharLevelDecoder`.
    """
    patch_config, char_config = build_configs()

    class Text2ScoreLMHeadModel(PreTrainedModel):
        special_token_id = 0
        bos_token_id = 1
        eos_token_id = 2

        def __init__(self) -> None:
            super().__init__(patch_config)
            self.patch_level_model = PatchLevelEncoderDecoder(patch_config, text_encoder)
            self.char_level_decoder = upstream.CharLevelDecoder(char_config)

        def forward(self, plan: Any, patches: Any, masks: Any) -> Any:
            patches = patches.reshape(len(patches), -1, PATCH_SIZE)
            encoded = self.patch_level_model(plan, patches, masks)["last_hidden_state"]

            # The same mask pair NotaGen and MelodyT5 use: drop the last real patch from
            # the encoded side and the first from the targets, so patch i predicts patch
            # i+1 across a ragged batch.
            left_shift = masks * (masks.flip(1).cumsum(1).flip(1) > 1)
            masks[:, 0] = 0
            return self.char_level_decoder(encoded[left_shift == 1], patches[masks == 1])

        def encode_patches(self, plan: Any, patches: Any) -> Any:
            patches = patches.reshape(len(patches), -1, PATCH_SIZE)
            return self.patch_level_model(plan, patches)["last_hidden_state"]

    return Text2ScoreLMHeadModel()
