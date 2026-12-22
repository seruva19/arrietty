"""Minimal native Moonbeam network matching the released checkpoint names.

The implementation reproduces the custom compound embeddings, multi-attribute
rotary attention and GRU event decoder without importing Moonbeam's mixed-license
``llama_recipes`` package.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True, slots=True)
class MoonbeamOutput:
    loss: torch.Tensor | None
    hidden_states: torch.Tensor
    generation_logits: torch.Tensor | None
    valid_subevents: int


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.variance_epsilon = eps

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        dtype = hidden.dtype
        normalized = hidden.float() * torch.rsqrt(hidden.float().pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return self.weight * normalized.to(dtype)


class FundamentalMusicEmbedding(nn.Module):
    def __init__(self, width: int, base: int) -> None:
        super().__init__()
        self.d_model, self.base = width, base
        # Match the released Moonbeam embedding: the trainable translation is
        # initialized uniformly before checkpoint loading or standalone use.
        self.translation_bias = nn.Parameter(torch.rand(1, width))
        self.linear_fme = nn.Linear(width, width)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        indices = torch.arange(self.d_model, device=values.device)
        angles = 1 / torch.pow(
            torch.tensor(float(self.base), device=values.device),
            2 * (indices // 2) / self.d_model,
        )
        phase = values.unsqueeze(-1).to(self.linear_fme.weight.dtype) * angles.to(self.linear_fme.weight.dtype)
        encoded = torch.empty_like(phase)
        encoded[..., 0::2] = phase[..., 0::2].sin()
        encoded[..., 1::2] = phase[..., 1::2].cos()
        return self.linear_fme(encoded + self.translation_bias.to(encoded.dtype))


class WordEmbedding(nn.Module):
    def __init__(self, vocab_size: int, width: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, width)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.embedding(values)


def _rotate_half(value: torch.Tensor) -> torch.Tensor:
    first, second = value.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def _apply_rope(value: torch.Tensor, positions: torch.Tensor, base: int) -> torch.Tensor:
    width = value.shape[-1]
    inv = 1 / (float(base) ** (torch.arange(0, width, 2, device=value.device).float() / width))
    with torch.autocast(device_type=value.device.type if value.device.type != "mps" else "cpu", enabled=False):
        frequencies = positions.float().unsqueeze(-1) * inv
        phase = torch.cat((frequencies, frequencies), dim=-1)
        cosine, sine = phase.cos().unsqueeze(1), phase.sin().unsqueeze(1)
    return value * cosine.to(value.dtype) + _rotate_half(value) * sine.to(value.dtype)


def _repeat_kv(value: torch.Tensor, repeats: int) -> torch.Tensor:
    if repeats == 1:
        return value
    batch, heads, length, width = value.shape
    return value[:, :, None].expand(batch, heads, repeats, length, width).reshape(batch, heads * repeats, length, width)


class MoonbeamAttention(nn.Module):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        width = int(config["hidden_size"])
        self.num_heads = int(config["num_attention_heads"])
        self.num_key_value_heads = int(config["num_key_value_heads"])
        self.head_dim = width // self.num_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(width, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(width, width, bias=False)
        self.bases = (199_999, 1_031, 19, 20, 199_999, 131)

    def forward(self, hidden: torch.Tensor, positions: torch.Tensor,
                attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        batch, length, _ = hidden.shape
        query = self.q_proj(hidden).view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        key = self.k_proj(hidden).view(batch, length, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value = self.v_proj(hidden).view(batch, length, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        # Two query heads and one KV head per attribute in both released variants.
        query_groups = query.view(batch, 6, self.num_heads // 6, length, self.head_dim)
        key_groups = key.view(batch, 6, self.num_key_value_heads // 6, length, self.head_dim)
        safe = positions.clone()
        safe[safe[..., 0].eq(-1)] = 0
        safe[safe[..., 0].eq(-2)] = 2**15
        safe[safe < 0] = 0
        query = torch.cat([_apply_rope(query_groups[:, index], safe[..., index], self.bases[index])
                           for index in range(6)], dim=1)
        key = torch.cat([_apply_rope(key_groups[:, index], safe[..., index], self.bases[index])
                         for index in range(6)], dim=1)
        key, value = _repeat_kv(key, self.num_key_value_groups), _repeat_kv(value, self.num_key_value_groups)
        mask = None
        if attention_mask is not None:
            valid = attention_mask.bool()
            causal = torch.ones(length, length, dtype=torch.bool, device=hidden.device).tril()
            mask = (valid[:, None, None, :] & causal[None, None, :, :])
        attended = F.scaled_dot_product_attention(query, key, value, attn_mask=mask,
                                                  dropout_p=0.0, is_causal=mask is None)
        return self.o_proj(attended.transpose(1, 2).contiguous().view(batch, length, -1))


class MoonbeamMLP(nn.Module):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        width, intermediate = int(config["hidden_size"]), int(config["intermediate_size"])
        self.gate_proj = nn.Linear(width, intermediate, bias=False)
        self.up_proj = nn.Linear(width, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, width, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(hidden)) * self.up_proj(hidden))


class MoonbeamLayer(nn.Module):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        width = int(config["hidden_size"])
        self.self_attn = MoonbeamAttention(config)
        self.mlp = MoonbeamMLP(config)
        self.input_layernorm = RMSNorm(width)
        self.post_attention_layernorm = RMSNorm(width)

    def forward(self, hidden: torch.Tensor, positions: torch.Tensor,
                attention_mask: torch.Tensor | None) -> torch.Tensor:
        hidden = hidden + self.self_attn(self.input_layernorm(hidden), positions, attention_mask)
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


class MoonbeamBackbone(nn.Module):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        width, part = int(config["hidden_size"]), int(config["hidden_size"]) // 6
        self.onset_embedding = FundamentalMusicEmbedding(part, 199_999)
        self.dur_embedding = FundamentalMusicEmbedding(part, 1_031)
        self.octave_embedding = FundamentalMusicEmbedding(part, 19)
        self.pitch_embedding = FundamentalMusicEmbedding(part, 20)
        self.instrument_embedding = WordEmbedding(int(config["instrument_vocab_size"]), part)
        self.velocity_embedding = FundamentalMusicEmbedding(part, 131)
        self.supplementary_embedding = nn.Embedding(2, width)
        self.supplementary_MLP = nn.Sequential(nn.Linear(width, width // 2), nn.ReLU(), nn.Linear(width // 2, width))
        self.layers = nn.ModuleList(MoonbeamLayer(config) for _ in range(int(config["num_hidden_layers"])))
        self.norm = RMSNorm(width)

    def embed_tokens(self, compounds: torch.Tensor) -> torch.Tensor:
        special_sos = compounds[..., 0].eq(-1).unsqueeze(-1)
        special_eos = compounds[..., 0].eq(-2).unsqueeze(-1)
        safe = compounds.clamp_min(0)
        pieces = (
            self.onset_embedding(safe[..., 0]), self.dur_embedding(safe[..., 1]),
            self.octave_embedding(safe[..., 2]), self.pitch_embedding(safe[..., 3]),
            self.instrument_embedding(safe[..., 4].clamp_max(self.instrument_embedding.embedding.num_embeddings - 1)),
            self.velocity_embedding(safe[..., 5]),
        )
        embedded = torch.cat(pieces, dim=-1)
        sos = self.supplementary_embedding.weight[0].view(1, 1, -1)
        eos = self.supplementary_embedding.weight[1].view(1, 1, -1)
        embedded = torch.where(special_sos, sos, embedded)
        embedded = torch.where(special_eos, eos, embedded)
        return self.supplementary_MLP(embedded)

    def forward(self, compounds: torch.Tensor, attention_mask: torch.Tensor | None,
                *, gradient_checkpointing: bool = False) -> torch.Tensor:
        hidden = self.embed_tokens(compounds)
        for layer in self.layers:
            if gradient_checkpointing and self.training:
                from torch.utils.checkpoint import checkpoint

                hidden = checkpoint(
                    layer, hidden, compounds, attention_mask, use_reentrant=False
                )
            else:
                hidden = layer(hidden, compounds, attention_mask)
        return self.norm(hidden)


class MoonbeamDecoder(nn.Module):
    def __init__(self, width: int, layers: int) -> None:
        super().__init__()
        self.num_hidden_layers = layers
        self.gru = nn.GRU(width, width, num_layers=layers, batch_first=True)
        self.fc_out = nn.Linear(width, width)

    def forward(self, inputs: torch.Tensor, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        output, state = self.gru(inputs, hidden)
        return self.fc_out(output), state


class MoonbeamForCausalLM(nn.Module):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.config = config
        self.model = MoonbeamBackbone(config)
        decoder = config["decoder"]
        decoder_width, decoder_layers = int(decoder["hidden_size"]), int(decoder["num_hidden_layers"])
        self.decoder = MoonbeamDecoder(decoder_width, decoder_layers)
        self.decoder_embedding = nn.Embedding(int(config["decode_vocab_size"]), decoder_width)
        self.summary_projection = nn.Linear(int(config["hidden_size"]), decoder_width, bias=False)
        self.lm_head = nn.Linear(decoder_width, int(config["decode_vocab_size"]), bias=False)
        self.gradient_checkpointing = False

    def forward(self, input_ids: torch.Tensor, *, labels: torch.Tensor | None = None,
                attention_mask: torch.Tensor | None = None) -> MoonbeamOutput:
        hidden = self.model(input_ids, attention_mask, gradient_checkpointing=self.gradient_checkpointing)
        summaries = self.summary_projection(hidden)
        if labels is None:
            return MoonbeamOutput(None, summaries, None, 0)
        shifted_summary = summaries[:, :-1].reshape(-1, summaries.shape[-1])
        shifted_labels = labels[:, 1:].reshape(-1, labels.shape[-1])
        valid_events = shifted_labels[:, 1:].ne(-100).all(-1)
        if not bool(valid_events.any()):
            return MoonbeamOutput(summaries.sum() * 0, summaries, None, 0)
        event_labels = shifted_labels[valid_events]
        decoder_inputs = self.decoder_embedding(event_labels[:, :-1])
        initial = shifted_summary[valid_events].unsqueeze(0).expand(
            self.decoder.num_hidden_layers, -1, -1
        ).contiguous()
        decoded, _ = self.decoder(decoder_inputs, initial)
        logits = self.lm_head(decoded).float()
        targets = event_labels[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        return MoonbeamOutput(loss, summaries, logits, int(targets.numel()))

    def decode_event(self, summary: torch.Tensor, tokenizer: Any, *, temperature: float,
                     top_p: float, generator: torch.Generator | None = None) -> tuple[list[int], bool]:
        hidden = summary.unsqueeze(0).expand(self.decoder.num_hidden_layers, -1, -1).contiguous()
        current = torch.zeros(summary.shape[0], 1, dtype=torch.long, device=summary.device)
        chosen: list[int] = []
        ended = False
        for offset, size in zip(tokenizer.attribute_offsets, tokenizer.attribute_sizes):
            decoded, hidden = self.decoder(self.decoder_embedding(current), hidden)
            allowed = self.lm_head(decoded[:, -1]).float()[:, offset: offset + size]
            if temperature <= 0:
                local = allowed.argmax(-1)
            else:
                probabilities = torch.softmax(allowed / temperature, dim=-1)
                ordered, indices = probabilities.sort(descending=True)
                remove = ordered.cumsum(-1) - ordered > top_p
                ordered[remove] = 0
                ordered /= ordered.sum(-1, keepdim=True)
                sampled = torch.multinomial(ordered, 1, generator=generator).squeeze(-1)
                local = indices.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
            token = int(local[0]) + offset
            chosen.append(token)
            current = torch.tensor([[token]], dtype=torch.long, device=summary.device)
            ended = ended or int(local[0]) == size - 1
        return chosen, ended
