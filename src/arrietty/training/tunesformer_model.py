"""TunesFormer's dual decoder, restated.

Two GPT-2 stacks, one over bars and one over characters:

* the **patch-level decoder** reads a sequence of bars and produces one vector per bar.
  Its input is not token ids - it is a `Linear(PATCH_SIZE * 128, n_embd)` over the
  flattened one-hot of the bar's 32 characters. That is why its `GPT2Config` is built
  with `vocab_size=1`: the token embedding table exists but is never used, and giving it
  a realistic vocabulary would add unused parameters that then fail to match the
  released checkpoint.

* the **character-level decoder** writes the characters of the next bar. Its vocabulary
  is the 128 character codes.

**The join between them is an embedding substitution, and it is the whole model.** The
character decoder is fed `inputs_embeds`, not ids, and position 0 is *overwritten* with
the patch vector:

    inputs_embeds = cat((encoded_patch.unsqueeze(1), inputs_embeds[:, 1:, :]), dim=1)

So the bos token that every patch starts with is never actually embedded - its slot
carries the summary of everything before the bar instead. Two consequences worth
knowing:

1. Changing the bos id in a prompt has no effect on the first prediction because its
   embedding is discarded.
2. There is no cross-attention anywhere. The conditioning is one vector in one
   position, which is why a bar's generation cannot look back at the characters of
   earlier bars except through that vector.

**Training is shifted by a patch, not by a character.** `forward` pairs `encoded[:-1]`
with `patches[1:]`: the vector summarising bars 0..i predicts the characters of bar
i+1. The within-bar shift is `GPT2LMHeadModel`'s own, from passing `labels`. Getting
this wrong gives a model that copies the bar it was shown - a loss that falls fast and a
sampler that repeats.
"""

from __future__ import annotations

import random
from typing import Any

import torch
from transformers import GPT2Config, GPT2LMHeadModel, GPT2Model, PreTrainedModel

from arrietty.configs.tunesformer import CHAR_VOCAB_SIZE, PATCH_LENGTH, PATCH_SIZE
from arrietty.training.tunesformer_data import BOS_TOKEN_ID, EOS_TOKEN_ID, PAD_TOKEN_ID

# Upstream's `config.py`. Baked into the released checkpoint.
PATCH_NUM_LAYERS = 9
CHAR_NUM_LAYERS = 3


def build_configs() -> tuple[GPT2Config, GPT2Config]:
    """The two `GPT2Config`s, exactly as upstream constructs them.

    Everything not passed is a `GPT2Config` default - 768 wide, 12 heads - and those
    defaults are what the released weights have, so they are not restated: a mismatch
    shows up as a shape error on load, which is the failure mode to want.
    """
    patch_config = GPT2Config(
        num_hidden_layers=PATCH_NUM_LAYERS,
        max_length=PATCH_LENGTH,
        max_position_embeddings=PATCH_LENGTH,
        vocab_size=1,
    )
    char_config = GPT2Config(
        num_hidden_layers=CHAR_NUM_LAYERS,
        max_length=PATCH_SIZE,
        max_position_embeddings=PATCH_SIZE,
        vocab_size=CHAR_VOCAB_SIZE,
    )
    return patch_config, char_config


class PatchLevelDecoder(PreTrainedModel):
    """Bars in, one vector per bar out."""

    def __init__(self, config: GPT2Config) -> None:
        super().__init__(config)
        self.patch_embedding = torch.nn.Linear(PATCH_SIZE * CHAR_VOCAB_SIZE, config.n_embd)
        torch.nn.init.normal_(self.patch_embedding.weight, std=0.02)
        self.base = GPT2Model(config)

    def forward(self, patches: Any) -> Any:
        patches = torch.nn.functional.one_hot(patches, num_classes=CHAR_VOCAB_SIZE).float()
        patches = patches.reshape(len(patches), -1, PATCH_SIZE * CHAR_VOCAB_SIZE)
        patches = self.patch_embedding(patches.to(self.device))
        return self.base(inputs_embeds=patches)


class CharLevelDecoder(PreTrainedModel):
    """Characters of one bar, conditioned by replacing position 0."""

    pad_token_id = PAD_TOKEN_ID
    bos_token_id = BOS_TOKEN_ID
    eos_token_id = EOS_TOKEN_ID

    def __init__(self, config: GPT2Config) -> None:
        super().__init__(config)
        self.base = GPT2LMHeadModel(config)

    def forward(
        self,
        encoded_patches: Any,
        target_patches: Any,
        patch_sampling_batch_size: int = 0,
    ) -> Any:
        masks = target_patches == self.pad_token_id
        labels = target_patches.clone().masked_fill_(masks, -100)
        attention = torch.ones_like(labels).masked_fill_(labels == -100, 0)

        if 0 < patch_sampling_batch_size < target_patches.shape[0]:
            indices = list(range(len(target_patches)))
            random.shuffle(indices)
            selected = sorted(indices[:patch_sampling_batch_size])
            target_patches = target_patches[selected, :]
            attention = attention[selected, :]
            encoded_patches = encoded_patches[selected, :]
            labels = labels[selected, :]

        embeds = torch.nn.functional.embedding(
            target_patches, self.base.transformer.wte.weight
        )
        # Position 0 is the patch summary, not the bos embedding. See the module
        # docstring: this substitution is the entire conditioning path.
        embeds = torch.cat((encoded_patches.unsqueeze(1), embeds[:, 1:, :]), dim=1)
        return self.base(inputs_embeds=embeds, attention_mask=attention, labels=labels)

    def next_token_probabilities(self, encoded_patch: Any, tokens: Any) -> Any:
        """The distribution over the next character of the bar being written."""
        encoded_patch = encoded_patch.reshape(1, 1, -1)
        tokens = tokens.reshape(1, -1)
        embeds = torch.nn.functional.embedding(tokens, self.base.transformer.wte.weight)
        embeds = torch.cat((encoded_patch, embeds[:, 1:, :]), dim=1)
        logits = self.base(inputs_embeds=embeds).logits
        return torch.nn.functional.softmax(logits.squeeze(0)[-1], dim=-1)


class TunesFormer(PreTrainedModel):
    """The pair, with the patch shift that makes it autoregressive over bars."""

    pad_token_id = PAD_TOKEN_ID
    bos_token_id = BOS_TOKEN_ID
    eos_token_id = EOS_TOKEN_ID

    def __init__(self, encoder_config: GPT2Config, decoder_config: GPT2Config) -> None:
        super().__init__(encoder_config)
        self.patch_level_decoder = PatchLevelDecoder(encoder_config)
        self.char_level_decoder = CharLevelDecoder(decoder_config)

    def forward(self, patches: Any, patch_sampling_batch_size: int = 0) -> Any:
        patches = patches.reshape(len(patches), -1, PATCH_SIZE)
        encoded = self.patch_level_decoder(patches)["last_hidden_state"]
        # Bars 0..i predict bar i+1.
        return self.char_level_decoder(
            encoded.squeeze(0)[:-1, :],
            patches.squeeze(0)[1:, :],
            patch_sampling_batch_size,
        )

    def encode_patches(self, patches: Any) -> Any:
        patches = patches.reshape(len(patches), -1, PATCH_SIZE)
        return self.patch_level_decoder(patches)["last_hidden_state"]


def build_model() -> TunesFormer:
    """An untrained `TunesFormer` with the released shape."""
    patch_config, char_config = build_configs()
    return TunesFormer(patch_config, char_config)
