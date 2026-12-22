"""The M2UGen model, restated: LLaMA-2 7B with upstream's parallel low-rank weights and prefix adapters, the [AUD] output
projector, and MusicGen-medium as the music decoder.

Upstream's `llama/llama.py` and `llama/tokenizer.py` carry a GPL-3 header, so neither is vendored or imported; this module
restates the architecture from the checkpoint's own tensor names and shapes and from the MIT-licensed `llama/m2ugen.py`
(vendor/M2UGen, the demo Space's copy, which is the one that matches the release checkpoint):

* Every attention projection is `w(x) + l2(l1(x))` with rank-16 `lora_w*_l1/l2` beside `wq, wk, wv, wo`; `wq` and `wo`
  carry biases. The SwiGLU MLP is `w2(o) + l2(l1(o))`, `o = silu(w1(x) + ..) * (w3(x) + ..)`, all three with biases.
  RMSNorm eps 1e-5 (the release's `params.json`), rotary embeddings over 2,048 positions.
* The last 18 layers take a one-vector prefix adapter: `prefix_query[i]` (plus the MERT / ViT / ViViT feature for layers
  14-19 / 20-25 / 26-31). Its value `wv(adapter)` is added to every position scaled by `tanh(gate)`. In the release all
  1,024 gate values are exactly zero - `gate` is in none of upstream's trainable sets - so the adapter term is zero and the
  music, image and video encoders cannot influence the LLM. This module keeps the term (it is part of the function) and
  the backend reads text only.
* Vocabulary 32,008: LLaMA's 32,000 and `[AUD0]`..`[AUD7]` as added tokens.
* Generation (`M2UGen.generate`): the reply is sampled at temperature / top-p from the Alpaca prompt; when `[AUD0]`..`[AUD7]`
  have appeared in order the decoded reply (cut at the first newline, added tokens joined with spaces as the slow HF
  tokenizer decodes them) is the text MusicGen is conditioned on, at guidance 3.5 and `256 / 5` frames a second. The
  projector's output is computed by upstream but not passed to MusicGen, so it is not computed here.
* The training loss (`M2UGen.loss`) is upstream's `forward`: cross-entropy (ignore index 0) on the reply tokens, plus - for
  rows with a music caption - the MSE between the projector applied to the final hidden states that predict
  `[AUD0]`..`[AUD7]` (plus those tokens' embeddings) and 10x MusicGen's T5 encoding of the caption padded to 128 tokens.
  Upstream also adds a constant 100 when a comparison of logit *values* with token ids fails; it has no gradient and is
  omitted.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch import nn

DIM, N_LAYERS, N_HEADS, HEAD_DIM = 4096, 32, 32, 128
FFN_HIDDEN, LORA_RANK, NORM_EPS = 11008, 16, 1e-5
MAX_SEQ_LEN = 1024  # ModelArgs(max_seq_len=1024); rotary table covers twice that
BASE_VOCAB, AUD_TOKENS = 32000, 8
VOCAB = BASE_VOCAB + AUD_TOKENS
QUERY_LAYERS = 6  # prefix adapters on the last 3 x 6 layers
PROJ_HIDDEN, OUTPUT_TOKENS, OUTPUT_DIM = 512, 128, 768
CAPTION_TOKENS = 128
FEATURE_SCALE = 10.0
BOS, EOS, NEWLINE = 1, 2, 13
AUD_PATTERN = re.compile(r"\[AUD[0-7]\]")
ALPACA = ("Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n"
          "### Instruction:\n{instruction}\n\n### Response:")
LORA_TARGETS = ("wq", "wk", "wv", "wo", "w1", "w2", "w3")


@dataclass(frozen=True)
class Shape:
    dim: int = DIM
    layers: int = N_LAYERS
    heads: int = N_HEADS
    ffn: int = FFN_HIDDEN
    rank: int = LORA_RANK
    vocab: int = VOCAB
    max_seq_len: int = MAX_SEQ_LEN
    query_layers: int = QUERY_LAYERS
    eps: float = NORM_EPS

    @property
    def head_dim(self) -> int:
        return self.dim // self.heads


def format_prompt(instruction: str) -> str:
    return ALPACA.format(instruction=instruction)


def aud_text() -> str:
    return "".join(f"[AUD{i}]" for i in range(AUD_TOKENS))


class Tokenizer:
    """LLaMA's SentencePiece model with `[AUD0]`..`[AUD7]` added as ids 32000..32007, encoded as the slow HF tokenizer
    (legacy mode) encodes added tokens: the text is split on them and every other piece is encoded on its own."""

    def __init__(self, model_file: str | Path) -> None:
        import sentencepiece as spm

        self.sp = spm.SentencePieceProcessor(model_file=str(model_file))
        if self.sp.vocab_size() != BASE_VOCAB:
            raise ValueError(f"{model_file} has {self.sp.vocab_size()} pieces; LLaMA-2's tokenizer has {BASE_VOCAB}")
        self.aud_ids = list(range(BASE_VOCAB, VOCAB))

    def encode(self, text: str, bos: bool = True) -> list[int]:
        ids = [BOS] if bos else []
        position = 0
        for match in AUD_PATTERN.finditer(text):
            if match.start() > position:
                ids += self.sp.encode(text[position:match.start()])
            ids.append(BASE_VOCAB + int(match.group()[4]))
            position = match.end()
        if position < len(text):
            ids += self.sp.encode(text[position:])
        return ids

    def _pieces_to_text(self, ids: Sequence[int]) -> str:
        """`LlamaTokenizer.convert_tokens_to_string` (transformers 4.35, legacy): the first piece loses its word-boundary
        mark, and `<unk>` / `<s>` / `</s>` are written literally, preceded by a space unless they follow one another."""
        pieces = [self.sp.id_to_piece(int(i)) for i in ids]
        if pieces and pieces[0].startswith("▁"):
            pieces[0] = pieces[0][1:]
        out, run, previous_special = "", [], False
        for index, (token, piece) in enumerate(zip(ids, pieces)):
            if int(token) in (0, BOS, EOS):
                if not previous_special and index != 0:
                    out += " "
                out += self.sp.decode_pieces(run) + piece
                run, previous_special = [], True
            else:
                run.append(piece)
                previous_special = False
        return out + self.sp.decode_pieces(run)

    def decode(self, ids: Sequence[int]) -> str:
        """The slow HF tokenizer's decode: added tokens split the ids, every other run is converted on its own, empty
        runs are dropped, and the parts are joined with single spaces (`spaces_between_special_tokens`)."""
        parts: list[str] = []
        run: list[int] = []
        for token in ids:
            if token >= BASE_VOCAB:
                if run:
                    text = self._pieces_to_text(run)
                    if text:
                        parts.append(text)
                    run = []
                parts.append(f"[AUD{token - BASE_VOCAB}]")
            else:
                run.append(int(token))
        if run:
            parts.append(self._pieces_to_text(run))
        return " ".join(parts)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_float = x.float()
        return (x_float * torch.rsqrt(x_float.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.weight


def rotary_table(head_dim: int, positions: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2)[: head_dim // 2].float() / head_dim))
    angles = torch.outer(torch.arange(positions).float(), freqs)
    return angles.cos(), angles.sin()


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate consecutive (even, odd) channel pairs - upstream's complex form, `view_as_complex(x.reshape(.., -1, 2))`."""
    x_float = x.float()
    even, odd = x_float[..., 0::2], x_float[..., 1::2]
    cos, sin = cos[None, :, None, :], sin[None, :, None, :]
    out = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)
    return out.type_as(x)


def _low_rank(base: nn.Linear, l1: nn.Linear, l2: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    return base(x) + l2(l1(x))


class Attention(nn.Module):
    def __init__(self, s: Shape) -> None:
        super().__init__()
        self.heads, self.head_dim = s.heads, s.head_dim
        self.wq = nn.Linear(s.dim, s.dim, bias=True)
        self.wk = nn.Linear(s.dim, s.dim, bias=False)
        self.wv = nn.Linear(s.dim, s.dim, bias=False)
        self.wo = nn.Linear(s.dim, s.dim, bias=True)
        for name in ("wq", "wk", "wv", "wo"):
            setattr(self, f"lora_{name}_l1", nn.Linear(s.dim, s.rank, bias=False))
            setattr(self, f"lora_{name}_l2", nn.Linear(s.rank, s.dim, bias=False))
        self.gate = nn.Parameter(torch.zeros(1, s.heads, 1, 1))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: torch.Tensor | None,
                adapter: torch.Tensor | None, cache: tuple[torch.Tensor, torch.Tensor] | None = None, start: int = 0) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        q = _low_rank(self.wq, self.lora_wq_l1, self.lora_wq_l2, x).view(bsz, seqlen, self.heads, self.head_dim)
        k = _low_rank(self.wk, self.lora_wk_l1, self.lora_wk_l2, x).view(bsz, seqlen, self.heads, self.head_dim)
        v = _low_rank(self.wv, self.lora_wv_l1, self.lora_wv_l2, x).view(bsz, seqlen, self.heads, self.head_dim)
        q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
        if cache is not None:
            cache[0][:bsz, start:start + seqlen] = k
            cache[1][:bsz, start:start + seqlen] = v
            k, v = cache[0][:bsz, :start + seqlen], cache[1][:bsz, :start + seqlen]
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        scores = torch.matmul(q, k.transpose(2, 3)) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores + mask
        output = torch.matmul(F.softmax(scores.float(), dim=-1).type_as(q), v)
        if adapter is not None:  # one adapter vector: its value, gated, on every position
            adapter_v = self.wv(adapter).view(adapter.shape[0], 1, self.heads, self.head_dim).transpose(1, 2)
            output = output + self.gate.tanh().to(output.dtype) * adapter_v.to(output.dtype)
        output = output.transpose(1, 2).contiguous().view(bsz, seqlen, -1)
        return _low_rank(self.wo, self.lora_wo_l1, self.lora_wo_l2, output)


class FeedForward(nn.Module):
    def __init__(self, s: Shape) -> None:
        super().__init__()
        self.w1 = nn.Linear(s.dim, s.ffn, bias=True)
        self.w2 = nn.Linear(s.ffn, s.dim, bias=True)
        self.w3 = nn.Linear(s.dim, s.ffn, bias=True)
        for name, (fan_in, fan_out) in {"w1": (s.dim, s.ffn), "w2": (s.ffn, s.dim), "w3": (s.dim, s.ffn)}.items():
            setattr(self, f"lora_{name}_l1", nn.Linear(fan_in, s.rank, bias=False))
            setattr(self, f"lora_{name}_l2", nn.Linear(s.rank, fan_out, bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.silu(_low_rank(self.w1, self.lora_w1_l1, self.lora_w1_l2, x)) * _low_rank(self.w3, self.lora_w3_l1, self.lora_w3_l2, x)
        return _low_rank(self.w2, self.lora_w2_l1, self.lora_w2_l2, out)


class Block(nn.Module):
    def __init__(self, s: Shape) -> None:
        super().__init__()
        self.attention = Attention(s)
        self.feed_forward = FeedForward(s)
        self.attention_norm = RMSNorm(s.dim, s.eps)
        self.ffn_norm = RMSNorm(s.dim, s.eps)

    def forward(self, x, cos, sin, mask, adapter=None, cache=None, start=0):  # noqa: ANN001 - hot path
        h = x + self.attention(self.attention_norm(x), cos, sin, mask, adapter, cache, start)
        return h + self.feed_forward(self.ffn_norm(h))


class Llama(nn.Module):
    def __init__(self, s: Shape) -> None:
        super().__init__()
        self.shape = s
        self.tok_embeddings = nn.Embedding(s.vocab, s.dim)
        self.layers = nn.ModuleList(Block(s) for _ in range(s.layers))
        self.norm = RMSNorm(s.dim, s.eps)
        self.output = nn.Linear(s.dim, s.vocab, bias=False)
        cos, sin = rotary_table(s.head_dim, s.max_seq_len * 2)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)


class ProjectionLayer(nn.Module):
    """Upstream's `llama/projector.py`: hidden states of the [AUD] positions (plus the tokens' embeddings) through a 4+4
    layer transformer against 128 learned queries, to 128 x 768."""

    def __init__(self, in_dim: int = DIM, out_dim: int = OUTPUT_DIM, num_output_tokens: int = OUTPUT_TOKENS) -> None:
        super().__init__()
        self.fc = nn.Linear(in_dim, PROJ_HIDDEN)
        self.tfm = nn.Transformer(batch_first=True, norm_first=False, d_model=PROJ_HIDDEN, num_encoder_layers=4, num_decoder_layers=4,
                                  dim_feedforward=PROJ_HIDDEN * 4, dropout=0.0, nhead=4)
        self.model = nn.Linear(PROJ_HIDDEN, out_dim)
        self.query_embs = nn.Parameter(torch.randn(1, num_output_tokens, PROJ_HIDDEN))

    def forward(self, x: torch.Tensor, input_embs: torch.Tensor) -> torch.Tensor:
        x = self.fc(x + input_embs)
        return self.model(self.tfm(x, self.query_embs.repeat(x.shape[0], 1, 1)))


class M2UGen(nn.Module):
    """The parts of the release this backend runs: the LLM, its prefix queries, the output projector and MusicGen.
    Parameter names match the release checkpoint (`llama.*`, `prefix_query.weight`, `output_projector.*`)."""

    def __init__(self, s: Shape = Shape()) -> None:
        super().__init__()
        self.shape = s
        self.llama = Llama(s)
        self.prefix_query = nn.Embedding(s.query_layers * 3, s.dim)
        self.output_projector = ProjectionLayer(s.dim)
        self.music: Any = None  # MusicgenForConditionalGeneration, attached by the loader
        self.processor: Any = None
        self.gradient_checkpointing = False

    def enable_gradient_checkpointing(self) -> None:
        # This runtime calls LLaMA blocks directly instead of its forward method.
        self.gradient_checkpointing = True

    # --- the transformer ---------------------------------------------------------------------------------------------
    def _adapters(self, bsz: int, dtype: torch.dtype, music: torch.Tensor | None = None) -> list[torch.Tensor | None]:
        """Layers 0-13 have none; 14-19 take `prefix_query[i]` plus the music feature when given; 20-31 the query alone
        (their image and video features are never supplied here)."""
        s = self.shape
        queries = self.prefix_query.weight.to(dtype).view(s.query_layers * 3, 1, 1, s.dim)
        plain = s.layers - 3 * s.query_layers
        adapters: list[torch.Tensor | None] = [None] * plain
        for i in range(3 * s.query_layers):
            query = queries[i].expand(bsz, 1, s.dim)
            adapters.append(query + music.to(dtype) if (music is not None and i < s.query_layers) else query)
        return adapters

    def hidden(self, tokens: torch.Tensor, cache: list | None = None, start: int = 0, music: torch.Tensor | None = None) -> torch.Tensor:
        """Final-layer hidden states (before the norm) for `tokens` at positions `start..`. `music` is a bridged music
        feature (B, 1, 4096); the released zero gates make this feature inactive."""
        bsz, seqlen = tokens.shape
        h = self.llama.tok_embeddings(tokens)
        cos = self.llama.rope_cos[start:start + seqlen]
        sin = self.llama.rope_sin[start:start + seqlen]
        mask = None
        if seqlen > 1:
            mask = torch.full((1, 1, seqlen, start + seqlen), float("-inf"), device=tokens.device)
            mask = torch.triu(mask, diagonal=start + 1).type_as(h)
        adapters = self._adapters(bsz, h.dtype, music)
        for index, layer in enumerate(self.llama.layers):
            if self.gradient_checkpointing and self.training and cache is None:
                from torch.utils.checkpoint import checkpoint

                h = checkpoint(layer, h, cos, sin, mask, adapters[index], use_reentrant=False)
            else:
                h = layer(h, cos, sin, mask, adapters[index], None if cache is None else cache[index], start)
        return h

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.llama.output(self.llama.norm(hidden)).float()

    # --- the objective ------------------------------------------------------------------------------------------------
    def caption_target(self, captions: Sequence[str]) -> torch.Tensor:
        """10 x MusicGen's T5 encoding of each caption, padded / cut to 128 tokens (upstream's `encoder_only` path)."""
        inputs = self.processor(text=list(captions), padding="max_length", max_length=CAPTION_TOKENS, truncation=True, return_tensors="pt")
        device = next(self.music.text_encoder.parameters()).device
        with torch.no_grad():
            encoded = self.music.text_encoder(input_ids=inputs["input_ids"].to(device), attention_mask=inputs["attention_mask"].to(device))
        return FEATURE_SCALE * encoded.last_hidden_state.float()

    def loss(self, tokens: torch.Tensor, labels: torch.Tensor, captions: Sequence[str] | None = None,
             targets: torch.Tensor | None = None, music: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Upstream's `(c_loss, mse_loss)`; the trainer optimises their sum."""
        final = self.hidden(tokens, music=music)
        logits = self.logits(final)[:, :-1]
        shifted = labels[:, 1:]
        if int((shifted != 0).sum()) == 0:
            c_loss = logits.mean() * 0
        else:
            c_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), shifted.reshape(-1), ignore_index=0)
        rows = [i for i, c in enumerate(captions or []) if c]
        if not rows:
            return c_loss, torch.zeros((), device=tokens.device)
        if targets is None:
            targets = self.caption_target([captions[i] for i in rows])
        hidden, embeds = [], []
        for row in rows:
            found = (shifted[row] == BASE_VOCAB).nonzero()
            if len(found) == 0:
                raise ValueError("a row with a music caption has no [AUD0] in its labels")
            s = int(found[0])
            hidden.append(final[row, s:s + AUD_TOKENS])
            embeds.append(self.llama.tok_embeddings(shifted[row, s:s + AUD_TOKENS]))
        projected = self.output_projector(torch.stack(hidden).float(), torch.stack(embeds).float())
        return c_loss, F.mse_loss(projected, targets.to(projected.device))

    # --- generation ---------------------------------------------------------------------------------------------------
    @torch.inference_mode()
    def reply(self, tokenizer: Tokenizer, instruction: str, *, max_gen_len: int, temperature: float, top_p: float,
              generator: torch.Generator | None = None) -> dict[str, Any]:
        device = self.llama.tok_embeddings.weight.device
        dtype = self.llama.tok_embeddings.weight.dtype
        prompt = tokenizer.encode(format_prompt(instruction))
        total = min(self.shape.max_seq_len, max_gen_len + len(prompt))
        s = self.shape
        cache = [(torch.zeros(1, total, s.heads, s.head_dim, device=device, dtype=dtype),
                  torch.zeros(1, total, s.heads, s.head_dim, device=device, dtype=dtype)) for _ in range(s.layers)]
        tokens = list(prompt)
        gathered = 0
        complete = False
        step_input = torch.tensor([prompt], device=device)
        start = 0
        for position in range(len(prompt), total):
            logits = self.logits(self.hidden(step_input, cache, start)[:, -1:])[0, -1]
            start += step_input.shape[1]
            if temperature > 0:
                next_token = sample_top_p(torch.softmax(logits / temperature, dim=-1), top_p, generator)
            else:
                next_token = int(logits.argmax())
            tokens.append(next_token)
            step_input = torch.tensor([[next_token]], device=device)
            if next_token == tokenizer.aud_ids[gathered]:
                gathered += 1
                if gathered == AUD_TOKENS:
                    complete, gathered = True, 0
            elif next_token == tokenizer.aud_ids[0]:
                gathered = 1
            if tokenizer.decode(tokens[position - 2:position + 1]) == "\n###":
                break
        new = tokens[len(prompt):len(prompt) + max_gen_len]
        if NEWLINE in new:
            new = new[:new.index(NEWLINE)]
        return {"text": tokenizer.decode(new), "tokens": len(tokens) - len(prompt), "music": complete,
                "aud_in_reply": sum(t >= BASE_VOCAB for t in new)}

    @torch.inference_mode()
    def render(self, caption: str, seconds: float, guidance_scale: float) -> tuple[Any, int]:
        inputs = self.processor(text=[caption], return_tensors="pt")
        device = next(self.music.parameters()).device
        audio = self.music.generate(**{k: v.to(device) for k, v in inputs.items()}, guidance_scale=guidance_scale,
                                    max_new_tokens=int(256 / 5 * seconds), do_sample=True)
        return audio[0, 0].float().cpu().numpy(), int(self.music.config.audio_encoder.sampling_rate)


def sample_top_p(probs: torch.Tensor, p: float, generator: torch.Generator | None = None) -> int:
    probs_sort, probs_idx = torch.sort(probs, dim=-1, descending=True)
    mask = torch.cumsum(probs_sort, dim=-1) - probs_sort > p
    probs_sort = probs_sort.masked_fill(mask, 0.0)
    probs_sort = probs_sort / probs_sort.sum(dim=-1, keepdim=True)
    choice = torch.multinomial(probs_sort, num_samples=1, generator=generator)
    return int(probs_idx[choice])


# --- examples -----------------------------------------------------------------------------------------------------------
def encode_example(tokenizer: Tokenizer, instruction: str, response: str, caption: str = "", max_words: int = MAX_SEQ_LEN) -> dict[str, Any]:
    """Upstream's instruction datasets: `format_prompt(q)` then the answer (with ` [AUD0]..[AUD7]` appended when the row
    has a music caption), tokenised with BOS and no EOS; labels are the tokens with the prompt's positions set to 0."""
    answer = f"{response} {aud_text()}" if caption else response
    prompt_ids = tokenizer.encode(format_prompt(instruction))
    ids = tokenizer.encode(format_prompt(instruction) + answer)[:max_words]
    labels = [0] * min(len(prompt_ids), len(ids)) + ids[len(prompt_ids):]
    if caption and BASE_VOCAB not in labels[1:]:
        raise ValueError(f"the reply was cut before [AUD0] at max_words={max_words}")
    return {"tokens": ids, "labels": labels, "caption": caption}


def collate(examples: Sequence[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    width = max(len(e["tokens"]) for e in examples)
    tokens = torch.zeros(len(examples), width, dtype=torch.long)
    labels = torch.zeros(len(examples), width, dtype=torch.long)
    for row, e in enumerate(examples):
        tokens[row, :len(e["tokens"])] = torch.tensor(e["tokens"])
        labels[row, :len(e["labels"])] = torch.tensor(e["labels"])
    return {"tokens": tokens.to(device), "labels": labels.to(device), "captions": [e["caption"] for e in examples]}


# --- loading ------------------------------------------------------------------------------------------------------------
def _strict(module: nn.Module, state: dict[str, torch.Tensor], label: str) -> None:
    want = module.state_dict()
    missing, unexpected = sorted(set(want) - set(state)), sorted(set(state) - set(want))
    wrong = [k for k in set(want) & set(state) if tuple(want[k].shape) != tuple(state[k].shape)]
    if missing or unexpected or wrong:
        raise RuntimeError(f"{label}: missing {missing[:4]} ({len(missing)}), unexpected {unexpected[:4]} ({len(unexpected)}), shape {wrong[:4]}")
    module.load_state_dict(state, strict=True, assign=True)


def musicgen_key(name: str) -> str:
    """transformers 4.35 saved EnCodec's weight norm as `weight_g` / `weight_v`; 5.x names them as parametrizations."""
    return name.replace(".conv.weight_g", ".conv.parametrizations.weight.original0").replace(".conv.weight_v", ".conv.parametrizations.weight.original1")


def load_m2ugen(root: Path, device: torch.device, *, dtype: torch.dtype = torch.bfloat16, music: bool = True) -> tuple[M2UGen, Tokenizer]:
    """Strict load of `llama.safetensors`, `bridges.safetensors` (prefix queries and projector) and, when `music`,
    `musicgen.safetensors` - every tensor consumed and every parameter filled."""
    from safetensors.torch import load_file

    from arrietty.assets.m2ugen import BRIDGES, LLAMA, MUSICGEN_DIR, TOKENIZER

    with torch.device("meta"):
        model = M2UGen()
    # Load CPU tensor views before transferring individual tensors to the device.
    llama = {k[len("llama."):]: v.to(dtype).to(device) for k, v in load_file(str(root / LLAMA), device="cpu").items()}
    _strict(model.llama, llama, "llama")
    del llama
    cos, sin = rotary_table(HEAD_DIM, MAX_SEQ_LEN * 2)  # non-persistent, so rebuilt rather than left on the meta device
    model.llama.rope_cos, model.llama.rope_sin = cos.to(device), sin.to(device)
    bridges = {k: v.to(device) for k, v in load_file(str(root / BRIDGES), device="cpu").items()}
    for prefix, module in (("prefix_query.", model.prefix_query), ("output_projector.", model.output_projector)):
        _strict(module, {k[len(prefix):]: v for k, v in bridges.items() if k.startswith(prefix)}, prefix[:-1])
    stray = [k for k in bridges if not k.startswith(("prefix_query.", "output_projector."))]
    if stray:
        raise RuntimeError(f"{BRIDGES} holds tensors this model does not place: {stray[:4]}")
    if music:
        from transformers import AutoProcessor, MusicgenForConditionalGeneration

        # Load the decoder at the configured dtype to limit resident memory.
        decoder, info = MusicgenForConditionalGeneration.from_pretrained(str(root / MUSICGEN_DIR), output_loading_info=True, dtype=dtype)
        problems = {k: v for k, v in info.items() if v and k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")}
        if problems:
            raise RuntimeError(f"musicgen did not load strictly: {problems}")
        model.music = decoder.to(device).eval()
        model.processor = AutoProcessor.from_pretrained(str(root / MUSICGEN_DIR))
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        if tensor.is_meta:
            raise RuntimeError(f"{name} was not loaded")
    if device.type == "cuda":
        torch.cuda.empty_cache()  # hand back any load transients so decode starts with a clean reserved pool
    return model.to(device), Tokenizer(root / TOKENIZER)
