"""MuseCoco without fairseq, fast-transformers or Transformers' BERT classes.

Two released models are restated in plain PyTorch, with parameter names equal to the checkpoints' so both load strictly:

* **Attribute-to-music** (`linear_transformer_lm_1billion`, 1.21 B parameters): a 24-layer, 2048-wide pre-LayerNorm decoder
  whose self-attention is fast-transformers' causally masked linear attention - `elu(x) + 1` feature maps, 24 heads of
  85 dimensions (2040 = 24 x 85, not 2048) - with fairseq's sinusoidal positions that start after the attribute prefix
  (`LinearTransformerDecoder.extract_features_scriptable`), a final LayerNorm and an untied output projection.
  Scoring uses the attention's matrix form; generation carries the running sums accumulated by the CUDA kernel.
  Both equal the kernel's
  `sum_{j<=i} (Q_i . K_j) V_j / (Q_i . sum_{j<=i} K_j + 1e-6)`.
* **Text-to-attribute** (`BertForAttributModel`, BERT-large with 60 classification heads): 60 `[unusedN]` embeddings,
  without positions, are prepended to the text; head `N` classifies the final hidden state at prefix position `N`
  through a separate pooler (`model.py`).

The vendored `midiprocessor` and `midi_data_extractor` packages (REMIGEN2 tokens, attribute extraction, MIDI decoding)
are upstream's own. They import by absolute package name, and `midi_data_extractor` loads its attribute units lazily
with `importlib`; so the packages are in `sys.modules` only inside `activated()`, and no generic name is left behind.
"""

from __future__ import annotations

import json
import math
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

from arrietty.config import ConfigError

STAGE2_DIR = "2-attribute2music_model"
STAGE1_DIR = "1-text2attribute_model"
DICT_FILE = f"{STAGE2_DIR}/data/truncated_2560/dict.txt"
ATT_KEY_FILE = f"{STAGE1_DIR}/data/att_key.json"
NUM_LABELS_FILE = f"{STAGE1_DIR}/num_labels.json"
PACKAGES = ("midiprocessor", "midi_data_extractor")

BOS, PAD, EOS, UNK = 0, 1, 2, 3
SEP = "<sep>"
# `CommandDataset.key_order`; I4, C1 and ST1 are always "not given" at inference (`convert_vector_to_token`)
KEY_ORDER = ("I1s2", "I4", "C1", "R1", "R3", "S2s1", "S4", "B1s1", "TS1s1", "K1", "T1s1", "P4", "ST1", "EM1", "TM1")
MULTI_HOT = ("I1s2", "S4")
INFERENCE_NA = {"I4": 28, "C1": 4, "ST1": 14}
# `2-attribute2music_dataprepare/config.py`: what `extract_data.py` reads from MIDI. The checkpoint's prefix also has
# I4, C1 and ST1, which that release neither extracts nor lets inference give; a piece without them has them "not given".
EXTRACTED = ("I1s2", "R1", "R3", "S2s1", "S4", "B1s1", "TS1s1", "K1", "T1s1", "P4", "EM1", "TM1")

A2M = SimpleNamespace(vocab=1253, dim=2048, heads=24, head_dim=85, layers=24, ffn=8192, dropout=0.1, eps=1e-6)
TRUNCATED_LENGTH = 2560  # the checkpoint's `--truncated_length`; pieces with more music tokens were never trained on
_LOADED: dict[str, SimpleNamespace] = {}


# ----------------------------------------------------------------------------------------------------- vendored packages
def vendor_root(config: Any) -> Path:
    vendor = config.trainer.vendor_repo
    if vendor is None or not (Path(vendor) / DICT_FILE).is_file():
        raise ConfigError("MuseCoco's vendored source is missing: vendor/MuseCoco")
    return Path(vendor)


def _is_package_module(name: str) -> bool:
    return any(name == p or name.startswith(p + ".") for p in PACKAGES)


def load_vendor(vendor: Path) -> SimpleNamespace:
    import importlib

    key = str((Path(vendor) / STAGE2_DIR).resolve())
    if key in _LOADED:
        return _LOADED[key]
    saved = {name: module for name, module in sys.modules.items() if _is_package_module(name)}
    for name in saved:
        del sys.modules[name]
    sys.path.insert(0, key)
    try:
        midiprocessor = importlib.import_module("midiprocessor")
        extractor = importlib.import_module("midi_data_extractor")
        importlib.import_module("midi_data_extractor.attribute_unit")
        modules = {name: module for name, module in sys.modules.items() if _is_package_module(name)}
    finally:
        sys.path.remove(key)
        for name in [n for n in sys.modules if _is_package_module(n)]:
            del sys.modules[name]
        sys.modules.update(saved)
    root = Path(vendor)
    upstream = SimpleNamespace(path=key, root=root, modules=modules, midiprocessor=midiprocessor, extractor=extractor, cache={})
    _LOADED[key] = upstream
    return upstream


@contextmanager
def activated(upstream: Any):
    """The vendored packages importable; and `miditoolkit.containers`, which midiprocessor's REMIGEN code names and
    miditoolkit 1.x moved to `miditoolkit.midi.containers`, aliased for the duration."""
    import miditoolkit
    import miditoolkit.midi.containers

    alias = not hasattr(miditoolkit, "containers")
    if alias:
        miditoolkit.containers = miditoolkit.midi.containers
    saved = {name: module for name, module in sys.modules.items() if _is_package_module(name)}
    for name in saved:
        del sys.modules[name]
    sys.modules.update(upstream.modules)
    sys.path.insert(0, upstream.path)
    try:
        yield upstream
    finally:
        sys.path.remove(upstream.path)
        for name in [n for n in sys.modules if _is_package_module(n)]:
            upstream.modules[name] = sys.modules.pop(name)  # lazily imported units stay with the vendor copy
        sys.modules.update(saved)
        if alias:
            del miditoolkit.containers


def _encoder(upstream: Any, method: str) -> Any:
    if method not in upstream.cache:
        with activated(upstream):
            upstream.cache[method] = upstream.midiprocessor.MidiEncoder(method)
    return upstream.cache[method]


def _data_extractor(upstream: Any) -> Any:
    """`extract_data.py`'s extractor: REMIGEN2 and the 12 attributes of `2-attribute2music_dataprepare/config.py`."""
    if "extractor" not in upstream.cache:
        with activated(upstream):
            upstream.cache["extractor"] = upstream.extractor.DataExtractor(None, encoding_method="REMIGEN2", attribute_list=list(EXTRACTED))
    return upstream.cache["extractor"]


def extract_pieces(upstream: Any, midi_path: Path) -> tuple[list[str], list[dict]]:
    """`extract_data.py`: REMIGEN2 tokens of the pitch-normalised song and its pieces of up to 16 bars (`random_2`), each
    with its token span and its attribute values; artist, genre and emotion are not read from MIDI (None)."""
    extractor = _data_extractor(upstream)
    with activated(upstream):
        tokens, _, _, info, _ = extractor.extract(str(Path(midi_path).parent), Path(midi_path).name, cut_method="random_2", normalize_pitch_value=True)
    return list(tokens), list(info["pieces"])


def extract_values(upstream: Any, midi_path: Path) -> dict[str, Any]:
    """The whole file's attribute values, as upstream's `evaluation/eval_acc_v3.py` reads a generated MIDI."""
    extractor = _data_extractor(upstream)
    with activated(upstream):
        return dict(extractor.extract(str(Path(midi_path).parent), Path(midi_path).name, cut_method="none")[3]["pieces"][0]["values"])


def attribute_vectors(upstream: Any, values: dict) -> dict[str, Any]:
    """`convert_value_dict_into_unit_dict(values, MidiEncoder('REMIGEN'))` and each unit's `get_vector(use=True)`, for
    the attributes the values carry (12 from `extract_data.py`, 15 in the authors' own `v3` data)."""
    encoder = _encoder(upstream, "REMIGEN")
    with activated(upstream):
        units = upstream.extractor.attribute_unit.convert_value_dict_into_unit_dict({k: values[k] for k in KEY_ORDER if k in values}, encoder)
        return {key: units[key].get_vector(use=True) for key in KEY_ORDER if key in units}


def decode_midi(upstream: Any, music_tokens: list[str], path: Path, method: str = "REMIGEN2") -> Any:
    """`MidiDecoder(method).decode_from_token_str_list`: REMIGEN2 for the model's tokens (upstream's generation script);
    REMIGEN reads the older layout of the example data in the repository's `data/truncated_2560`."""
    with activated(upstream):
        if f"decoder:{method}" not in upstream.cache:
            upstream.cache[f"decoder:{method}"] = upstream.midiprocessor.MidiDecoder(method)
        midi = upstream.cache[f"decoder:{method}"].decode_from_token_str_list(list(music_tokens))
    path.parent.mkdir(parents=True, exist_ok=True)
    midi.dump(str(path))
    return midi


# ------------------------------------------------------------------------------------------------ dictionary and prompts
class Dictionary:
    """fairseq's `Dictionary.load`: `<s> <pad> </s> <unk>`, then `dict.txt` in order."""

    def __init__(self, path: Path) -> None:
        self.symbols = ["<s>", "<pad>", "</s>", "<unk>"]
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                self.symbols.append(line.rstrip().rsplit(" ", 1)[0])
        self.indices = {word: index for index, word in enumerate(self.symbols)}
        if len(self.indices) != len(self.symbols):
            raise ConfigError(f"MuseCoco dictionary {path} has duplicate symbols")

    def __len__(self) -> int:
        return len(self.symbols)

    def index(self, word: str) -> int:
        return self.indices.get(word, UNK)

    def encode(self, words: Iterable[str]) -> list[int]:
        return [self.index(word) for word in words]

    def string(self, ids: Iterable[int]) -> list[str]:
        return [self.symbols[int(i)] for i in ids]


def dictionary(upstream_root: Path) -> Dictionary:
    return Dictionary(Path(upstream_root) / DICT_FILE)


def _get_id(vector: list[int]) -> int | None:
    """`A2M_task_new.get_id`: the index of the single 1, None when there is none, an error when there are several."""
    result = None
    for index, item in enumerate(vector):
        if item == 1:
            if result is not None:
                raise ValueError("This vector is not one-hot!")
            result = index
    return result


def full_command(vectors: dict[str, Any]) -> list[str]:
    """Every attribute as extracted - `get_input_command_token_v3` with a masking probability of 0; an attribute the
    values do not carry is "not given"."""
    tokens = []
    for key in KEY_ORDER:
        if key not in vectors:
            tokens.append(f"{key}_{INFERENCE_NA[key]}")
            continue
        vector = vectors[key]
        if isinstance(vector[0], (list, tuple)):
            tokens.extend(f"{key}_{m}_{_get_id(fine)}" for m, fine in enumerate(vector))
        else:
            tokens.append(f"{key}_{_get_id(vector)}")
    return tokens


def training_command(vectors: dict[str, Any], rng: Any) -> list[str]:
    """`get_input_command_token_v3` with `--command_mask_prob -1` (the checkpoint's): a random number of attributes is
    given; of a given multi-hot attribute, some true classes are given as yes and some others as no; the rest is NA."""
    keys = list(vectors)
    pool = list(range(1, 5)) * 5 + list(range(6, 9)) * 3 + list(range(9, len(keys))) * 2  # upstream's pool has no 5
    chosen = set(rng.choice(keys, int(rng.choice(pool)), replace=False).tolist())
    tokens = []
    for key in KEY_ORDER:
        if key not in vectors:  # not extracted (I4, C1, ST1 from `extract_data.py`): never given
            tokens.append(f"{key}_{INFERENCE_NA[key]}")
            continue
        vector = vectors[key]
        multi = isinstance(vector[0], (list, tuple))
        if key not in chosen:
            if multi:
                tokens.extend(f"{key}_{m}_{len(fine) - 1}" for m, fine in enumerate(vector))
            else:
                tokens.append(f"{key}_{len(vector) - 1}")
            continue
        if not multi:
            tokens.append(f"{key}_{_get_id(vector)}")
            continue
        true_pos = [i for i, fine in enumerate(vector) if fine[0] == 1]
        na_pos = [i for i, fine in enumerate(vector) if fine[0] != 1]
        chosen_true = set(rng.choice(true_pos, int(rng.integers(min(1, len(true_pos)), len(true_pos) + 1)), replace=False).tolist()) if true_pos else set()
        chosen_false = set(rng.choice(na_pos, int(rng.integers(min(1, len(na_pos)), len(na_pos) + 1)), replace=False).tolist()) if na_pos else set()
        for m, fine in enumerate(vector):
            if m in chosen_true:
                index = _get_id(fine)
            elif m in chosen_false:
                index = len(fine) - 2
            else:
                index = len(fine) - 1
            tokens.append(f"{key}_{m}_{index}")
    return tokens


def inference_command(labels: dict[str, Any]) -> list[str]:
    """`interactive_dict_v5_1billion.convert_vector_to_token`: one-hot labels per attribute; I4, C1 and ST1 are NA."""
    tokens = []
    for key in KEY_ORDER:
        if key not in labels:
            if key not in INFERENCE_NA:
                raise ValueError(f"error key={key} that does not exist.")
            tokens.append(f"{key}_{INFERENCE_NA[key]}")
        elif key in MULTI_HOT:
            tokens.extend(f"{key}_{i}_{_get_id(vector)}" for i, vector in enumerate(labels[key]))
        else:
            tokens.append(f"{key}_{_get_id(labels[key])}")
    return tokens


def example(vocab: Dictionary, command: list[str], music: list[str]) -> dict[str, Any]:
    """`CommandDataset.__getitem__` over fairseq's `eos`-break LM sample: source `</s> command <sep> music`, target the
    music then `</s>`, the command positions padded; `sep_pos` is the command's length including `<sep>`."""
    prefix = vocab.encode(command) + [vocab.index(SEP)]
    body = vocab.encode(music)
    return {"source": [EOS] + prefix + body, "target": [PAD] * len(prefix) + body + [EOS], "sep_pos": len(prefix)}


def collate(examples: list[dict[str, Any]], device: Any) -> dict[str, Any]:
    import torch

    width = max(len(e["source"]) for e in examples)
    pad = lambda rows: torch.tensor([r + [PAD] * (width - len(r)) for r in rows], dtype=torch.long, device=device)  # noqa: E731
    return {"source": pad([e["source"] for e in examples]), "target": pad([e["target"] for e in examples]),
            "sep_pos": [int(e["sep_pos"]) for e in examples], "ntokens": sum(len(e["source"]) for e in examples)}


# ------------------------------------------------------------------------------------------------ attribute-to-music LM
def sinusoidal_table(rows: int, dim: int, padding_idx: int = PAD) -> Any:
    """fairseq `SinusoidalPositionalEmbedding.get_embedding`."""
    import torch

    half = dim // 2
    scale = math.log(10000) / (half - 1)
    freqs = torch.exp(torch.arange(half, dtype=torch.float) * -scale)
    table = torch.arange(rows, dtype=torch.float).unsqueeze(1) * freqs.unsqueeze(0)
    table = torch.cat([torch.sin(table), torch.cos(table)], dim=1).view(rows, -1)
    if dim % 2 == 1:
        table = torch.cat([table, torch.zeros(rows, 1)], dim=1)
    table[padding_idx, :] = 0
    return table


def prefix_positions(tokens: Any, sep_pos: list[int], dim: int) -> Any:
    """Zero before `sep_pos`; from it, fairseq's `make_positions` over the rest (padding stays at the zero row)."""
    import torch

    batch, length = tokens.shape
    out = torch.zeros(batch, length, dim, device=tokens.device)
    longest = max([length - min(cut, length) for cut in sep_pos] + [0])
    if longest == 0:
        return out
    table = sinusoidal_table(longest + PAD + 1, dim).to(tokens.device)
    for row, cut in enumerate(sep_pos):
        if length > cut:
            segment = tokens[row, cut:]
            mask = segment.ne(PAD).long()
            out[row, cut:] = table[torch.cumsum(mask, dim=0) * mask + PAD]
    return out


def causal_linear_attention(q: Any, k: Any, v: Any, eps: float = A2M.eps) -> Any:
    """Matrix form of fast-transformers' `CausalLinearAttention` over already feature-mapped (B, L, H, d) tensors."""
    import torch

    scores = torch.einsum("blhd,bmhd->bhlm", q, k).tril()
    numerator = torch.einsum("bhlm,bmhd->blhd", scores, v)
    return numerator / (scores.sum(-1).transpose(1, 2) + eps)[..., None]


def _nn():
    import torch
    from torch import nn
    from torch.nn import functional as F

    class LinearSelfAttention(nn.Module):
        def __init__(self, dim: int, heads: int, head_dim: int) -> None:
            super().__init__()
            self.heads, self.head_dim = heads, head_dim
            self.q_proj = nn.Linear(dim, heads * head_dim)
            self.k_proj = nn.Linear(dim, heads * head_dim)
            self.v_proj = nn.Linear(dim, heads * head_dim)
            self.out_proj = nn.Linear(heads * head_dim, dim)

        def _qkv(self, x: Any, key_mask: Any) -> tuple[Any, Any, Any]:
            b, l, _ = x.shape
            # upstream computes the attention in float32 (`causal_linear` casts); so does this, under any autocast
            q = F.elu(self.q_proj(x).float().view(b, l, self.heads, self.head_dim)) + 1
            k = F.elu(self.k_proj(x).float().view(b, l, self.heads, self.head_dim)) + 1
            v = self.v_proj(x).float().view(b, l, self.heads, self.head_dim)
            if key_mask is not None:
                k = k * key_mask[:, :, None, None].float()
            return q, k, v

        def forward(self, x: Any, key_mask: Any = None) -> Any:
            q, k, v = self._qkv(x, key_mask)
            with torch.autocast(device_type=x.device.type, enabled=False):
                out = causal_linear_attention(q, k, v)
            return self.out_proj(out.reshape(x.shape[0], x.shape[1], -1).to(x.dtype))

        def step(self, x: Any, state: dict[str, Any]) -> Any:
            """The same attention over new positions, continuing running sums of K (x) V and K."""
            q, k, v = self._qkv(x, None)
            outer = torch.einsum("blhd,blhe->blhde", k, v).cumsum(1) + state["kv"][:, None]
            keys = k.cumsum(1) + state["k"][:, None]
            numerator = torch.einsum("blhd,blhde->blhe", q, outer)
            out = numerator / (torch.einsum("blhd,blhd->blh", q, keys) + A2M.eps)[..., None]
            state["kv"], state["k"] = outer[:, -1], keys[:, -1]
            return self.out_proj(out.reshape(x.shape[0], x.shape[1], -1).to(x.dtype))

    class DecoderLayer(nn.Module):
        """fairseq `TransformerDecoderLayer` with `decoder_normalize_before`, no activation dropout, no encoder attention."""

        def __init__(self, cfg: Any) -> None:
            super().__init__()
            self.self_attn = LinearSelfAttention(cfg.dim, cfg.heads, cfg.head_dim)
            self.self_attn_layer_norm = nn.LayerNorm(cfg.dim, eps=1e-5)
            self.fc1 = nn.Linear(cfg.dim, cfg.ffn)
            self.fc2 = nn.Linear(cfg.ffn, cfg.dim)
            self.final_layer_norm = nn.LayerNorm(cfg.dim, eps=1e-5)
            self.dropout = nn.Dropout(cfg.dropout)

        def _ffn(self, x: Any) -> Any:
            residual = x
            x = self.final_layer_norm(x)
            x = self.fc2(F.gelu(self.fc1(x).float()).type_as(x))
            return residual + self.dropout(x)

        def forward(self, x: Any, key_mask: Any = None) -> Any:
            x = x + self.dropout(self.self_attn(self.self_attn_layer_norm(x), key_mask))
            return self._ffn(x)

        def step(self, x: Any, state: dict[str, Any]) -> Any:
            x = x + self.dropout(self.self_attn.step(self.self_attn_layer_norm(x), state))
            return self._ffn(x)

    class AttributeToMusicLM(nn.Module):
        def __init__(self, cfg: Any = A2M) -> None:
            super().__init__()
            self.cfg = cfg
            self.embed_tokens = nn.Embedding(cfg.vocab, cfg.dim, padding_idx=PAD)
            self.layers = nn.ModuleList(DecoderLayer(cfg) for _ in range(cfg.layers))
            self.layer_norm = nn.LayerNorm(cfg.dim, eps=1e-5)
            self.output_projection = nn.Linear(cfg.dim, cfg.vocab, bias=False)
            self.dropout = nn.Dropout(cfg.dropout)
            self.embed_scale = math.sqrt(cfg.dim)
            self.gradient_checkpointing = False

        def forward(self, tokens: Any, sep_pos: list[int]) -> Any:
            from torch.utils.checkpoint import checkpoint

            x = self.embed_scale * self.embed_tokens(tokens) + prefix_positions(tokens, sep_pos, self.cfg.dim)
            x = self.dropout(x)
            key_mask = tokens.ne(PAD)
            for layer in self.layers:
                if self.gradient_checkpointing and self.training:
                    x = checkpoint(layer, x, key_mask, use_reentrant=False)
                else:
                    x = layer(x, key_mask)
            return self.output_projection(self.layer_norm(x))

        def new_state(self, batch: int, device: Any) -> list[dict[str, Any]]:
            h, d = self.cfg.heads, self.cfg.head_dim
            return [{"kv": torch.zeros(batch, h, d, d, device=device), "k": torch.zeros(batch, h, d, device=device)} for _ in self.layers]

        def step(self, tokens: Any, start: int, sep_pos: int, state: list[dict[str, Any]]) -> Any:
            """Logits for new tokens at absolute indices [start, start + T), continuing `state`."""
            length = tokens.shape[1]
            absolute = torch.arange(start, start + length, device=tokens.device)
            table = sinusoidal_table(max(start + length - sep_pos, 0) + PAD + 1, self.cfg.dim).to(tokens.device)
            index = torch.where(absolute >= sep_pos, absolute - sep_pos + PAD + 1, torch.full_like(absolute, PAD))
            x = self.embed_scale * self.embed_tokens(tokens) + table[index][None]
            for layer, layer_state in zip(self.layers, state):
                x = layer.step(x, layer_state)
            return self.output_projection(self.layer_norm(x))

    return SimpleNamespace(AttributeToMusicLM=AttributeToMusicLM, LinearSelfAttention=LinearSelfAttention)


def build_attribute_to_music(cfg: Any = A2M) -> Any:
    return _nn().AttributeToMusicLM(cfg)


# the fairseq checkpoint's two entries that are not parameters: a version buffer and the sinusoid's device placeholder
A2M_NON_PARAMETERS = ("decoder.version", "decoder.embed_positions._float_tensor")


def load_attribute_to_music(path: Path, device: Any, dtype: Any = None) -> Any:
    from safetensors.torch import load_file

    state = load_file(str(path))
    model = build_attribute_to_music()
    renamed = {key[len("decoder."):]: value for key, value in state.items() if key not in A2M_NON_PARAMETERS}
    missing, unexpected = model.load_state_dict(renamed, strict=False)
    if missing or unexpected:
        raise ConfigError(f"MuseCoco attribute-to-music weights do not match: missing {missing[:4]}, unexpected {unexpected[:4]}")
    model = model.to(device)
    return model.to(dtype) if dtype is not None else model


def token_nll(model: Any, batch: dict[str, Any]) -> tuple[Any, int]:
    """fairseq's `cross_entropy` criterion: summed NLL over non-pad targets, and the count of non-pad targets."""
    from torch.nn import functional as F

    logits = model(batch["source"], batch["sep_pos"])
    lprobs = F.log_softmax(logits.float(), dim=-1)
    nll = F.nll_loss(lprobs.view(-1, lprobs.size(-1)), batch["target"].view(-1), ignore_index=PAD, reduction="sum")
    return nll, int(batch["target"].ne(PAD).sum())


def sample_music(model: Any, prefix: list[int], sep_pos: int, count: int, *, top_k: int, temperature: float, min_len: int,
                 max_len: int, generator: Any) -> list[list[int]]:
    """`CommandSequenceGenerator` with `search.Sampling`: tokens[0] is `</s>`; the prefix is forced; pad is never drawn;
    `</s>` is forbidden before step `min_len` and forced at `max_len`; each draw is top-k of the tempered distribution."""
    import torch
    from torch.nn import functional as F

    device = next(model.parameters()).device
    rows = [[EOS] + list(prefix) for _ in range(count)]
    state = model.new_state(count, device)
    with torch.no_grad():
        start = torch.tensor([[EOS] + list(prefix)] * count, dtype=torch.long, device=device)
        logits = model.step(start, 0, sep_pos, state)[:, -1]
        done = [False] * count
        step = len(prefix)  # the next token to write goes to index step + 1
        while step <= max_len and not all(done):
            lprobs = F.log_softmax(logits.float() / temperature, dim=-1)
            lprobs[lprobs != lprobs] = -math.inf
            lprobs[:, PAD] = -math.inf
            if step >= max_len:
                lprobs[:, :EOS] = -math.inf
                lprobs[:, EOS + 1:] = -math.inf
            elif step < min_len:
                lprobs[:, EOS] = -math.inf
            if top_k > 0:
                values, indices = lprobs.topk(top_k)
                drawn = indices.gather(1, torch.multinomial(values.exp(), 1, generator=generator))
            else:
                drawn = torch.multinomial(lprobs.exp(), 1, generator=generator)
            for row in range(count):
                if not done[row]:
                    rows[row].append(int(drawn[row]))
                    done[row] = int(drawn[row]) == EOS
            step += 1
            if not all(done):
                logits = model.step(drawn, step, sep_pos, state)[:, -1]
    return rows


# ------------------------------------------------------------------------------------------------ text-to-attribute BERT
def _bert_nn():
    import torch
    from torch import nn
    from torch.nn import functional as F

    class Embeddings(nn.Module):
        def __init__(self, cfg: dict) -> None:
            super().__init__()
            self.word_embeddings = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"], padding_idx=cfg.get("pad_token_id", 0))
            self.position_embeddings = nn.Embedding(cfg["max_position_embeddings"], cfg["hidden_size"])
            self.token_type_embeddings = nn.Embedding(cfg["type_vocab_size"], cfg["hidden_size"])
            self.LayerNorm = nn.LayerNorm(cfg["hidden_size"], eps=cfg["layer_norm_eps"])

    class SelfAttention(nn.Module):
        def __init__(self, cfg: dict) -> None:
            super().__init__()
            size = cfg["hidden_size"]
            self.query, self.key, self.value = nn.Linear(size, size), nn.Linear(size, size), nn.Linear(size, size)

    class DenseNorm(nn.Module):
        def __init__(self, cfg: dict, inner: int) -> None:
            super().__init__()
            self.dense = nn.Linear(inner, cfg["hidden_size"])
            self.LayerNorm = nn.LayerNorm(cfg["hidden_size"], eps=cfg["layer_norm_eps"])

    class Attention(nn.Module):
        def __init__(self, cfg: dict) -> None:
            super().__init__()
            self.self = SelfAttention(cfg)
            self.output = DenseNorm(cfg, cfg["hidden_size"])

    class Intermediate(nn.Module):
        def __init__(self, cfg: dict) -> None:
            super().__init__()
            self.dense = nn.Linear(cfg["hidden_size"], cfg["intermediate_size"])

    class Layer(nn.Module):
        def __init__(self, cfg: dict) -> None:
            super().__init__()
            self.heads = cfg["num_attention_heads"]
            self.attention = Attention(cfg)
            self.intermediate = Intermediate(cfg)
            self.output = DenseNorm(cfg, cfg["intermediate_size"])

        def forward(self, x: Any, additive_mask: Any) -> Any:
            b, l, size = x.shape
            split = lambda t: t.view(b, l, self.heads, size // self.heads).transpose(1, 2)  # noqa: E731
            sa = self.attention.self
            scores = split(sa.query(x)) @ split(sa.key(x)).transpose(-1, -2) / math.sqrt(size // self.heads)
            context = (torch.softmax(scores + additive_mask, dim=-1) @ split(sa.value(x))).transpose(1, 2).reshape(b, l, size)
            attended = self.attention.output.LayerNorm(self.attention.output.dense(context) + x)
            inner = F.gelu(self.intermediate.dense(attended))
            return self.output.LayerNorm(self.output.dense(inner) + attended)

    class Encoder(nn.Module):
        def __init__(self, cfg: dict) -> None:
            super().__init__()
            self.layer = nn.ModuleList(Layer(cfg) for _ in range(cfg["num_hidden_layers"]))

    class Pooler(nn.Module):
        def __init__(self, cfg: dict) -> None:
            super().__init__()
            self.dense = nn.Linear(cfg["hidden_size"], cfg["hidden_size"])

    class Bert(nn.Module):
        def __init__(self, cfg: dict) -> None:
            super().__init__()
            self.embeddings = Embeddings(cfg)
            self.encoder = Encoder(cfg)
            self.pooler = Pooler(cfg)  # upstream's `MusicBertModel.pooler`: in the checkpoint, never used for the heads

    class TextToAttribute(nn.Module):
        def __init__(self, cfg: dict, num_labels: dict[str, int], cls_ids: list[int]) -> None:
            super().__init__()
            self.num_labels = num_labels
            self.register_buffer("cls_ids", torch.tensor(cls_ids, dtype=torch.long), persistent=False)
            self.bert = Bert(cfg)
            self.pooler = Pooler(cfg)
            self.classifieratt = nn.ModuleList(nn.Linear(cfg["hidden_size"], n) for n in num_labels.values())

        def forward(self, input_ids: Any, attention_mask: Any) -> list[Any]:
            emb = self.bert.embeddings
            b, l = input_ids.shape
            positions = torch.arange(l, device=input_ids.device)[None]
            types = torch.zeros_like(input_ids)
            text = emb.word_embeddings(input_ids) + emb.token_type_embeddings(types) + emb.position_embeddings(positions)
            prefix = emb.word_embeddings(self.cls_ids)[None].expand(b, -1, -1) + emb.token_type_embeddings(torch.zeros_like(self.cls_ids))[None]
            x = emb.LayerNorm(torch.cat([prefix, text], dim=1))
            mask = torch.cat([torch.ones(b, len(self.cls_ids), device=input_ids.device, dtype=attention_mask.dtype), attention_mask], dim=1)
            additive = (1.0 - mask[:, None, None, :].to(x.dtype)) * torch.finfo(x.dtype).min
            for layer in self.bert.encoder.layer:
                x = layer(x, additive)
            return [head(torch.tanh(self.pooler.dense(x[:, index]))) for index, head in enumerate(self.classifieratt)]

    return TextToAttribute


def load_text_to_attribute(directory: Path, upstream_root: Path, device: Any) -> tuple[Any, Any, list[str]]:
    """The BERT classifier, its tokenizer (from `tokenizer.json`: lower-cased, [CLS] text [SEP], padded to 256) and the
    60 head names in `att_key.json` order."""
    from safetensors.torch import load_file
    from tokenizers import Tokenizer

    cfg = json.loads((Path(directory) / "config.json").read_text(encoding="utf-8"))
    att_key = json.loads((Path(upstream_root) / ATT_KEY_FILE).read_text(encoding="utf-8"))
    num_labels = json.loads((Path(upstream_root) / NUM_LABELS_FILE).read_text(encoding="utf-8"))
    tokenizer = Tokenizer.from_file(str(Path(directory) / "tokenizer.json"))
    cls_ids = [tokenizer.token_to_id(f"[unused{i}]") for i in range(len(num_labels))]
    if list(num_labels) != att_key or None in cls_ids:
        raise ConfigError("MuseCoco's att_key.json and num_labels.json disagree, or the tokenizer lacks [unusedN]")
    model = _bert_nn()(cfg, num_labels, cls_ids)
    state = load_file(str(Path(directory) / "model.safetensors"))
    missing, unexpected = model.load_state_dict({k: v for k, v in state.items() if k != "bert.embeddings.position_ids"}, strict=False)
    if missing or unexpected:
        raise ConfigError(f"MuseCoco text-to-attribute weights do not match: missing {missing[:4]}, unexpected {unexpected[:4]}")
    return model.to(device).eval(), tokenizer, att_key


def predict_labels(model: Any, tokenizer: Any, att_key: list[str], texts: list[str], device: Any) -> list[dict[str, Any]]:
    """`main.py --do_predict` (argmax one-hot per head) followed by `stage2_pre.py` (I1s2_* and S4_* heads grouped)."""
    import torch

    encodings = tokenizer.encode_batch(list(texts))
    ids = torch.tensor([e.ids for e in encodings], dtype=torch.long, device=device)
    mask = torch.tensor([e.attention_mask for e in encodings], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = model(ids, mask)
    results = []
    for row in range(len(texts)):
        one_hot = {}
        for name, head in zip(att_key, logits):
            vector = [0] * head.shape[-1]
            vector[int(head[row].argmax())] = 1
            one_hot[name] = vector
        labels = {k: v for k, v in one_hot.items() if not k.startswith(("I1s2", "S4"))}
        labels["I1s2"] = [one_hot[k] for k in att_key if k[:4] == "I1s2"]
        labels["S4"] = [one_hot[k] for k in att_key if k[:2] == "S4"]
        results.append(labels)
    return results
