from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer


AUDIO_END = 151670
AUDIO_CFG = 151654
AUDIO_OFFSET = 151675
SEMANTIC_VOCAB = 16384
AR_CFG_SCALE = 1.5
AR_TOP_K = 50
FRAMES_PER_SECOND = 25
SPECIAL_TAG_RE = re.compile(r"<\|([^|]*)\|>")
LEADING_TAGS_RE = re.compile(r"^[ \t]*((?:\[[^\]]+\][ \t]*)+)")


def derive_seed(seed: int, *parts: str) -> int:
    digest = hashlib.blake2b(digest_size=8, person=b"music-domain")
    digest.update(int(seed).to_bytes(8, "little", signed=False))
    for part in parts:
        value = str(part).encode("utf-8")
        digest.update(len(value).to_bytes(4, "little"))
        digest.update(value)
    return int.from_bytes(digest.digest(), "little") & ((1 << 63) - 1)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(hidden_states, (hidden_states.shape[-1],), self.weight, self.eps)


class DepthBlock(nn.Module):
    def __init__(self, dim: int = 4096, heads: int = 16, intermediate: int = 6144):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.input_layernorm = RMSNorm(dim, eps=1e-6)
        self.post_attention_layernorm = RMSNorm(dim, eps=1e-6)
        self.attn = nn.Module()
        self.attn.to_q = nn.Linear(dim, dim, bias=False)
        self.attn.to_k = nn.Linear(dim, dim, bias=False)
        self.attn.to_v = nn.Linear(dim, dim, bias=False)
        self.attn.to_out = nn.Linear(dim, dim, bias=False)
        self.gate_proj = nn.Linear(dim, intermediate, bias=False)
        self.up_proj = nn.Linear(dim, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, dim, bias=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        norm = self.input_layernorm(inputs)
        shape = (*norm.shape[:2], self.heads, self.head_dim)
        query = self.attn.to_q(norm).view(shape).transpose(1, 2)
        key = self.attn.to_k(norm).view(shape).transpose(1, 2)
        value = self.attn.to_v(norm).view(shape).transpose(1, 2)
        mask = torch.full((norm.shape[1], norm.shape[1]), torch.finfo(norm.dtype).min, device=norm.device, dtype=norm.dtype).triu_(1)
        attended = F.scaled_dot_product_attention(query, key, value, attn_mask=mask).transpose(1, 2).flatten(2)
        hidden = inputs + self.attn.to_out(attended)
        norm = self.post_attention_layernorm(hidden)
        return hidden + self.down_proj(F.silu(self.gate_proj(norm)) * self.up_proj(norm))


class RVQDepthDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.audio_embeddings = nn.Embedding(1024 * 7, 4096)
        self.projection = nn.Linear(4096, 4096, bias=False)
        self.pos_embedding = nn.Embedding(16, 4096)
        self.layers = nn.ModuleList([DepthBlock() for _ in range(4)])
        self.norm = RMSNorm(4096, eps=1e-6)
        self.audio_heads = nn.ModuleList([nn.Linear(4096, 1024, bias=False) for _ in range(7)])

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = inputs + self.pos_embedding(torch.arange(inputs.shape[1], device=inputs.device))[None]
        for layer in self.layers:
            hidden = layer(hidden)
        return self.norm(hidden)


def sample_token(logits: torch.Tensor, generator: torch.Generator, top_k: int = AR_TOP_K) -> torch.Tensor:
    values = torch.nan_to_num(logits.float(), nan=-1e9, posinf=1e9, neginf=-1e9)
    threshold = torch.topk(values, min(top_k, values.shape[-1]), dim=-1).values[..., -1, None]
    probabilities = torch.nan_to_num(torch.softmax(values.masked_fill(values < threshold, -torch.inf), dim=-1), nan=0.0)
    probabilities = probabilities / probabilities.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return torch.multinomial(probabilities, 1, generator=generator).squeeze(-1)


def build_prompt(caption: str, lyrics: str) -> str:
    def rewrite(match: re.Match[str]) -> str:
        parts = match.group(1).strip().split(None, 1)
        return f"{parts[0]} is {parts[1]}" if len(parts) == 2 else parts[0]

    clean_lines = []
    for line in SPECIAL_TAG_RE.sub(rewrite, caption).splitlines():
        line = re.sub(r"^\s{0,3}#{1,6}\s+|^\s*[*+-]\s+", "", line)
        clean_lines.append(re.sub(r"\*+([^*\n]+)\*+", r"\1", line).rstrip())
    clean_caption = re.sub(r"\n{2,}", "\n", "\n".join(clean_lines).replace("• ", ""))
    lyric_lines = []
    for line in lyrics.splitlines():
        match = LEADING_TAGS_RE.match(line)
        lyric_lines.append(match.group(1).strip() if match else line)
    normalized = "\n".join(lyric_lines).replace("] ", "]\n").replace(" [", "\n[")
    normalized = "[start]\n" + re.sub(r"\[([^]]+)\]", lambda match: f"[{match.group(1).lower()}]", normalized)
    return f"<|im_start|><|caption_start|>{clean_caption}<|caption_end|><|lyrics_start|>{normalized}<|lyrics_end|><|im_end|><|audio_start|>"


def load_conditioner(repo_or_path: str, *, device: torch.device, dtype: torch.dtype, ar_adapter: Path | None = None):
    language_model = AutoModelForCausalLM.from_pretrained(repo_or_path, subfolder="language_model", torch_dtype=dtype, low_cpu_mem_usage=True)
    if ar_adapter is not None:
        config_path = ar_adapter / "adapter_config.json" if ar_adapter.is_dir() else ar_adapter.parent / "adapter_config.json"
        metadata = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
        if metadata.get("backend") == "minimax_music3":
            from arrietty.training.music3_core.adapters import load_adapter

            load_adapter(language_model, ar_adapter)
        else:
            from peft import PeftModel

            language_model = PeftModel.from_pretrained(language_model, ar_adapter).merge_and_unload()
    language_model = language_model.to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(repo_or_path, subfolder="tokenizer")
    decoder = RVQDepthDecoder()
    path = Path(repo_or_path) / "rvq_depth_decoder" / "diffusion_pytorch_model.safetensors"
    if not path.is_file():
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(repo_or_path, "rvq_depth_decoder/diffusion_pytorch_model.safetensors"))
    decoder.load_state_dict(load_file(path), strict=True)
    return language_model, decoder.to(device=device, dtype=dtype).eval(), tokenizer
