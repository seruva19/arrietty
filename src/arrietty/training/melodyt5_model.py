"""MelodyT5's architecture: a tied patch-level encoder-decoder, plus a character decoder.

TunesFormer reads a sequence of bars and writes the next one. MelodyT5 reads a *whole
score* and writes another, so the patch level is an encoder-decoder rather than a single
stack:

* `PatchLevelEnDecoder` is a `transformers.EncoderDecoderModel` over bar vectors. Both
  sides take `inputs_embeds` from the same `Linear(PATCH_SIZE * 128, n_embd)` over the
  one-hot of a bar's 64 characters - there are no token ids at this level at all, which
  is why both `GPT2Config`s are built with `vocab_size=1`.
* `CharLevelDecoder` writes the characters of one output bar, conditioned by having its
  position 0 overwritten with that bar's vector - the same substitution TunesFormer
  uses, and the same consequence: the bos token is never embedded.

**The two patch stacks share their weights.** `SHARE_WEIGHTS = True` is upstream's
default and the released checkpoint stores identical bar-level encoder and decoder
tensors. Upstream constructs the model with

    EncoderDecoderModel.from_encoder_decoder_pretrained(
        "random_model", "random_model", tie_encoder_decoder=True
    )

where `random_model/` is a scratch folder created by `random_model.py`. Arrietty instead
composes the configuration in memory so a separate scratch checkpoint is unnecessary.

In Transformers 5, `tie_encoder_decoder` remains a configuration field but does not
walk and alias the two stacks. Loading the released checkpoint initializes both copies
equally, but training requires object-level sharing to keep them tied.

`tie_stacks` below performs that aliasing explicitly, and `build_model` calls it. Object
identity is the relevant invariant because
`Module.parameters()` deduplicates shared tensors and therefore reports the same number
for aliased and separate equal-valued tensors.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
from transformers import (
    EncoderDecoderConfig,
    EncoderDecoderModel,
    GPT2Config,
    GPT2LMHeadModel,
    PreTrainedModel,
)

from arrietty.configs.melodyt5 import (
    CHAR_NUM_LAYERS,
    PATCH_LENGTH,
    PATCH_NUM_LAYERS,
    PATCH_SIZE,
)
from arrietty.training.bar_patching import (
    BOS_TOKEN_ID,
    CHAR_VOCAB_SIZE,
    EOS_TOKEN_ID,
    PAD_TOKEN_ID,
)


def build_configs() -> tuple[GPT2Config, GPT2Config]:
    """The two `GPT2Config`s, exactly as upstream constructs them.

    Everything not passed is a `GPT2Config` default - 768 wide, 12 heads - and those
    defaults are what the released weights have.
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


class PatchLevelEnDecoder(PreTrainedModel):
    """Bars in, bars out - with the two stacks sharing one set of weights."""

    def __init__(self, config: GPT2Config) -> None:
        super().__init__(config)
        self.patch_embedding = torch.nn.Linear(PATCH_SIZE * CHAR_VOCAB_SIZE, config.n_embd)
        torch.nn.init.normal_(self.patch_embedding.weight, std=0.02)

        # Upstream builds the pair by round-tripping a scratch checkpoint through
        # `from_encoder_decoder_pretrained`. The composed config preserves the same
        # encoder-decoder structure without requiring that scratch directory;
        # `tie_stacks` below establishes the required parameter aliases.
        #
        # The deep copy is load-bearing. `from_encoder_decoder_configs` MUTATES the
        # config it is handed for the decoder side, setting `is_decoder` and
        # `add_cross_attention`; passing the same object twice therefore gives the
        # ENCODER cross-attention as well, and the model gains a `crossattention` block
        # in every encoder layer that the released checkpoint has no weights for.
        # Two independent copies preserve the encoder/decoder roles from upstream.
        composed = EncoderDecoderConfig.from_encoder_decoder_configs(
            copy.deepcopy(config), copy.deepcopy(config)
        )
        composed.tie_encoder_decoder = True
        self.config = composed
        self.base = EncoderDecoderModel(config=composed)

        self.base.config.pad_token_id = PAD_TOKEN_ID
        self.base.config.decoder_start_token_id = BOS_TOKEN_ID

    def forward(
        self,
        patches: Any,
        masks: Any,
        decoder_patches: Any,
        decoder_masks: Any,
    ) -> Any:
        patches = torch.nn.functional.one_hot(patches, num_classes=CHAR_VOCAB_SIZE).float()
        patches = patches.reshape(len(patches), -1, PATCH_SIZE * CHAR_VOCAB_SIZE)
        patches = self.patch_embedding(patches.to(self.device))

        decoder_patches = torch.nn.functional.one_hot(
            decoder_patches, num_classes=CHAR_VOCAB_SIZE
        ).float()
        decoder_patches = decoder_patches.reshape(
            len(decoder_patches), -1, PATCH_SIZE * CHAR_VOCAB_SIZE
        )
        decoder_patches = self.patch_embedding(decoder_patches.to(self.device))

        if masks is None or decoder_masks is None:
            return self.base(
                inputs_embeds=patches,
                decoder_inputs_embeds=decoder_patches,
                output_hidden_states=True,
            )["decoder_hidden_states"][-1]
        return self.base(
            inputs_embeds=patches,
            attention_mask=masks,
            decoder_inputs_embeds=decoder_patches,
            decoder_attention_mask=decoder_masks,
            output_hidden_states=True,
        )["decoder_hidden_states"][-1]


class CharLevelDecoder(PreTrainedModel):
    """Characters of one output bar, conditioned by replacing position 0."""

    pad_token_id = PAD_TOKEN_ID
    bos_token_id = BOS_TOKEN_ID
    eos_token_id = EOS_TOKEN_ID

    def __init__(self, config: GPT2Config) -> None:
        super().__init__(config)
        self.base = GPT2LMHeadModel(config)

    def forward(self, encoded_patches: Any, target_patches: Any) -> Any:
        masks = target_patches == self.pad_token_id
        labels = target_patches.clone().masked_fill_(masks, -100)
        attention = torch.ones_like(labels).masked_fill_(labels == -100, 0)

        embeds = torch.nn.functional.embedding(
            target_patches, self.base.transformer.wte.weight
        )
        # Position 0 carries the bar's vector, not the bos embedding.
        embeds = torch.cat((encoded_patches.unsqueeze(1), embeds[:, 1:, :]), dim=1)
        return self.base(inputs_embeds=embeds, attention_mask=attention, labels=labels)

    def next_token_probabilities(self, encoded_patch: Any, tokens: Any) -> Any:
        encoded_patch = encoded_patch.reshape(1, 1, -1)
        tokens = tokens.reshape(1, -1)
        embeds = torch.nn.functional.embedding(tokens, self.base.transformer.wte.weight)
        embeds = torch.cat((encoded_patch, embeds[:, 1:, :]), dim=1)
        logits = self.base(inputs_embeds=embeds).logits
        return torch.nn.functional.softmax(logits.squeeze(0)[-1], dim=-1)


class MelodyT5(PreTrainedModel):
    pad_token_id = PAD_TOKEN_ID
    bos_token_id = BOS_TOKEN_ID
    eos_token_id = EOS_TOKEN_ID

    def __init__(self, encoder_config: GPT2Config, decoder_config: GPT2Config) -> None:
        super().__init__(encoder_config)
        self.patch_level_decoder = PatchLevelEnDecoder(encoder_config)
        self.char_level_decoder = CharLevelDecoder(decoder_config)

    def forward(
        self, patches: Any, masks: Any, decoder_patches: Any, decoder_masks: Any
    ) -> Any:
        """The training pass, with upstream's two mask adjustments.

        `left_shift_masks` drops the LAST real patch of each example, and
        `decoder_masks[:, 0] = 0` drops the first. Together they pair the vector after
        bar *i* with the characters of bar *i+1*, across a ragged batch - which is what
        a fixed slice cannot do once the examples have different lengths.
        """
        patches = patches.reshape(len(patches), -1, PATCH_SIZE)
        decoder_patches = decoder_patches.reshape(len(decoder_patches), -1, PATCH_SIZE)
        encoded = self.patch_level_decoder(patches, masks, decoder_patches, decoder_masks)

        left_shift_masks = decoder_masks * (
            decoder_masks.flip(1).cumsum(1).flip(1) > 1
        )
        decoder_masks[:, 0] = 0

        encoded = encoded[left_shift_masks == 1]
        decoder_patches = decoder_patches[decoder_masks == 1]
        return self.char_level_decoder(encoded, decoder_patches)["loss"]

    def encode_patches(self, patches: Any, decoder_patches: Any) -> Any:
        patches = patches.reshape(len(patches), -1, PATCH_SIZE)
        decoder_patches = decoder_patches.reshape(len(decoder_patches), -1, PATCH_SIZE)
        return self.patch_level_decoder(patches, None, decoder_patches, None)


def tie_stacks(model: "MelodyT5") -> int:
    """Share every bar-level parameter the two stacks have in common. Returns how many.

    The encoder is a `GPT2Model` and the decoder a `GPT2LMHeadModel` wrapping another,
    so the names line up under `decoder.transformer.`. The decoder's cross-attention has
    no twin and is left alone - which is the whole reason this is a name-by-name walk
    rather than assigning one module to the other.
    """
    encoder = model.patch_level_decoder.base.encoder
    decoder = model.patch_level_decoder.base.decoder.transformer
    decoder_modules = dict(decoder.named_modules())

    tied = 0
    for name, parameter in encoder.named_parameters():
        module_path, _, attribute = name.rpartition(".")
        target = decoder_modules.get(module_path)
        if target is None:
            continue
        twin = getattr(target, attribute, None)
        if twin is None or twin.shape != parameter.shape:
            continue
        setattr(target, attribute, parameter)
        tied += 1
    return tied


def build_model() -> MelodyT5:
    """An untrained `MelodyT5` with the released shape and genuinely tied patch stacks."""
    patch_config, char_config = build_configs()
    model = MelodyT5(patch_config, char_config)
    tie_stacks(model)
    return model
