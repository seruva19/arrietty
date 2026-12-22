"""Shared Shao checkpoint, tokenizer, and codec helpers.

The Shao backbone ships as a Megatron distributed checkpoint (`backbone/iter_0036000/*.distcp`)
plus a Lightning-wrapped DAC RVQ codec (`dac_rvq_2490000.ckpt`). This module provides:

* ``load_dac`` — loads the DAC codec, stripping the Lightning ``generator.`` prefix (without the
  strip ``load_state_dict(strict=False)`` silently loads NOTHING and the codec runs on random
  weights, so stripping the prefix is required).
* ``encode_codes`` / ``codes_to_audio_ids`` — DAC encode a clip and interleave the two coarse
  codebooks into backbone token ids (q0 = 128256 + code0, q1 = 129280 + code1).
* ``build_instrumental_prompt`` / ``resolve_tokenizer_dir`` / ``load_tokenizer`` — the text prompt
  prefix (BOS + meta + EOM + language + EOM + reserved_token_{dur} + EOT + BOA).
* ``ensure_backbone_hf`` — a two-step, no-Megatron conversion (distcp -> consolidated .pt via a
  stub-megatron unpickler -> HF LlamaForCausalLM directory ``backbone_hf/``) run automatically the
  first time training/generation needs the HF backbone.
* super-resolution helpers (``ensure_superres_consolidated`` + ``superres_expand``) used by the
  full (64-codebook) generation path.

The user-provided pinned DAC decoder code (``dac_rvq.py`` / ``dac.py`` / ``rvq.py``) is imported by
inserting ``<vendor_repo>/models/Decoder`` onto ``sys.path``. Arrietty does not redistribute it.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

import torch
import torchaudio

from arrietty.config import ConfigError

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]

# --- token layout -----------------------------------------------------------
VQ0_START = 128256
VQ1_START = 129280
NUM_Q = 64
TASK0_MARKER = 128255
NO_USE = 128004
DECODER_SAMPLE_RATE = 44100
CODEC_FPS = 21.5

# HF Llama conversion dimensions for the released Shao checkpoint.
NUM_LAYERS = 24
HIDDEN = 2048
N_HEADS = 32
N_KV = 8
HEAD_DIM = 64
FFN = 5632
VOCAB = 130432
Q_PER_GROUP = N_HEADS // N_KV  # 4
ROPE_BASE = 500000.0
EPS = 1e-6

# --- prompt special tokens (Llama-3 tokenizer) ------------------------------
_BOS = "<|begin_of_text|>"
_EOM = "<|eom_id|>"
_EOT = "<|eot_id|>"
_BOA = "<|python_tag|>"


def decoder_root(vendor_repo: Path) -> Path:
    return Path(vendor_repo) / "models" / "Decoder"


def dac_yaml_path(vendor_repo: Path) -> Path:
    return decoder_root(vendor_repo) / "dac_rvq_1024_64_golden.yaml"


def _ensure_decoder_on_path(vendor_repo: Path) -> str:
    dec = str(decoder_root(vendor_repo))
    if dec not in sys.path:
        sys.path.insert(0, dec)
    return dec


def build_instrumental_prompt(metadata: str, duration: int = 0) -> str:
    """Instrumental prompt prefix (mirrors vendor backend_worker.compose_prompt_text).

    ``metadata`` is the genre/tags/description text and defaults to "electronic".
    """
    meta = (metadata or "electronic").strip() or "electronic"
    return f"{_BOS}{meta}{_EOM}Instrumental{_EOM}<|reserved_special_token_{duration}|>{_EOT}{_BOA}"


def resolve_tokenizer_dir(vendor_repo: Path, variant_dir: Path) -> Path:
    """Find the Llama-3 prompt tokenizer directory.

    The upstream Shao weights repo does not ship a tokenizer;
    the vendor repo expects it at ``models/Tokenizer`` (backend_worker.TOKENIZER_PATH). We also
    accept a ``tokenizer/`` subdir under the checkpoints variant dir as an override.
    """
    candidates = [
        Path(variant_dir) / "tokenizer",
        decoder_root(vendor_repo).parent / "Tokenizer",  # vendor_repo/models/Tokenizer
    ]
    for cand in candidates:
        if cand.is_dir() and (cand / "tokenizer.json").is_file():
            return cand
    raise ConfigError(
        "Shao prompt tokenizer not found. Place the Llama-3 tokenizer (tokenizer.json + config) "
        f"at either {candidates[0]} or {candidates[1]}. It is not published in the weights repo."
    )


def load_tokenizer(vendor_repo: Path, variant_dir: Path) -> Any:
    from transformers import AutoTokenizer

    tok_dir = resolve_tokenizer_dir(vendor_repo, variant_dir)
    return AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=False, local_files_only=True)


def load_dac(dac_ckpt: Path, vendor_repo: Path, device: str) -> Any:
    """Load the DAC RVQ codec. The Lightning checkpoint stores the codec under ``generator.``;
    without stripping it, strict=False silently loads nothing and the codec runs on random
    weights."""
    _ensure_decoder_on_path(vendor_repo)
    from omegaconf import OmegaConf
    from dac_rvq import DacRVQ  # type: ignore  # vendored: models/Decoder/dac_rvq.py

    cfg = OmegaConf.to_container(OmegaConf.load(str(dac_yaml_path(vendor_repo))), resolve=True)
    dac = DacRVQ(cfg)
    from omegaconf.base import ContainerMetadata, Metadata
    from omegaconf.dictconfig import DictConfig
    from omegaconf.listconfig import ListConfig
    from omegaconf.nodes import AnyNode

    import collections

    with torch.serialization.safe_globals(
        [DictConfig, ListConfig, AnyNode, Metadata, ContainerMetadata, Any, dict, list, int, collections.defaultdict, collections.OrderedDict]
    ):
        st = torch.load(str(dac_ckpt), map_location="cpu", weights_only=True)
    if not isinstance(st, dict):
        raise ConfigError("Shao DAC checkpoint must contain a tensor state dictionary")
    st = st.get("state_dict", st)
    if not isinstance(st, dict) or any(not isinstance(k, str) or not isinstance(v, torch.Tensor) for k, v in st.items()):
        raise ConfigError("Shao DAC checkpoint contains values outside the tensor state dictionary")
    sd = {k[len("generator."):]: v for k, v in st.items() if k.startswith("generator.")}
    miss, unexp = dac.load_state_dict(sd, strict=False)
    if miss or unexp:
        raise ConfigError(f"Shao DAC load mismatch: missing={len(miss)} unexpected={len(unexp)}")
    return dac.eval().to(device)


def encode_codes(dac: Any, wav_path: Path, device: str, max_sec: float = 18.0) -> torch.Tensor:
    """Encode a clip to DAC codes [64, T] (stereo, 44.1 kHz)."""
    wav, sr = torchaudio.load(str(wav_path))
    if sr != DECODER_SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav, sr, DECODER_SAMPLE_RATE)
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)
    wav = wav[:2, : int(DECODER_SAMPLE_RATE * max_sec)].unsqueeze(0).to(device)
    with torch.no_grad():
        codes = dac.encode(wav).squeeze()
    if codes.shape[0] != 64:
        codes = codes.t()
    return codes  # [64, T]


def codes_to_audio_ids(codes: torch.Tensor) -> list[int]:
    """Interleave the two coarse codebooks into backbone token ids: q0, q1, q0, q1, ..."""
    c0, c1 = codes[0].tolist(), codes[1].tolist()
    out: list[int] = []
    for a, b in zip(c0, c1):
        out += [VQ0_START + int(a), VQ1_START + int(b)]
    return out


# ===========================================================================
# distcp -> consolidated -> HF Llama conversion (no Megatron install required)
# ===========================================================================
class _MegatronStubFinder:
    """Meta-path finder that supplies a ``megatron`` package stub so a Megatron distcp can be
    unpickled without installing Megatron-Core."""

    def __init__(self) -> None:
        import importlib.abc
        import importlib.machinery
        import types

        class _Stub:
            def __init__(self, *a: Any, **k: Any) -> None:
                pass

            def __call__(self, *a: Any, **k: Any) -> Any:
                return self

        class _FakeModule(types.ModuleType):
            __path__: list[str] = []

            def __getattr__(self, n: str) -> Any:
                if n.startswith("__") and n.endswith("__"):
                    raise AttributeError(n)
                return _Stub

        self._Stub = _Stub
        self._FakeModule = _FakeModule
        self._ModuleSpec = importlib.machinery.ModuleSpec

    def find_spec(self, full: str, path: Any = None, target: Any = None) -> Any:
        if full == "megatron" or full.startswith("megatron."):
            return self._ModuleSpec(full, self, is_package=True)
        return None

    def create_module(self, spec: Any) -> Any:
        m = self._FakeModule(spec.name)
        m.__path__ = []
        return m

    def exec_module(self, m: Any) -> None:
        pass


def consolidate_distcp(distcp_dir: Path, out_pt: Path) -> Path:
    """Load a Megatron distributed checkpoint into a flat state dict and save it as a single .pt.

    Reads metadata, allocates empty tensors, then uses dcp.load and saves HF shards.
    Runs on CPU, single rank, no process group.
    """
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint import FileSystemReader

    finder = _MegatronStubFinder()
    sys.meta_path.insert(0, finder)
    try:
        reader = FileSystemReader(str(distcp_dir))
        md = reader.read_metadata()
        sd: dict[str, torch.Tensor] = {}
        for k, v in md.state_dict_metadata.items():
            if "optim" in k.lower() or "rng" in k.lower():
                continue
            if k.endswith("_extra_state") or "_extra_state/" in k:
                continue
            size = getattr(v, "size", None)
            if size is None:
                continue
            dt = getattr(getattr(v, "properties", None), "dtype", torch.float32)
            sd[k] = torch.empty(tuple(size), dtype=dt)
        dcp.load(sd, storage_reader=reader)
    finally:
        if finder in sys.meta_path:
            sys.meta_path.remove(finder)
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(sd, str(out_pt))
    return out_pt


def _split_qkv(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Megatron fused qkv -> (q, k, v). Layout: [ng, q_per_group+2, head_dim, ...] (group-major)."""
    extra = w.shape[1:]  # () for bias, (HIDDEN,) for weight
    w = w.view(N_KV, Q_PER_GROUP + 2, HEAD_DIM, *extra)
    q = w[:, :Q_PER_GROUP].reshape(N_KV * Q_PER_GROUP * HEAD_DIM, *extra)
    k = w[:, Q_PER_GROUP].reshape(N_KV * HEAD_DIM, *extra)
    v = w[:, Q_PER_GROUP + 1].reshape(N_KV * HEAD_DIM, *extra)
    return q, k, v


def consolidated_to_hf(consolidated_pt: Path, out_dir: Path) -> Path:
    """Map the consolidated Megatron tensors onto a stock HF LlamaForCausalLM and save it.

    RoPE = half-split with NO permute (rotary_interleaved=False); SwiGLU weight_w -> gate,
    weight_v -> up.
    """
    from transformers import LlamaConfig, LlamaForCausalLM

    sd = torch.load(str(consolidated_pt), map_location="cpu", weights_only=True)
    if not isinstance(sd, dict) or any(not isinstance(k, str) or not isinstance(v, torch.Tensor) for k, v in sd.items()):
        raise ConfigError("Shao consolidated checkpoint must contain only named tensors")
    cfg = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=FFN,
        num_hidden_layers=NUM_LAYERS,
        num_attention_heads=N_HEADS,
        num_key_value_heads=N_KV,
        head_dim=HEAD_DIM,
        hidden_act="silu",
        max_position_embeddings=16384,
        rms_norm_eps=EPS,
        rope_theta=ROPE_BASE,
        attention_bias=True,
        mlp_bias=True,
        tie_word_embeddings=False,
    )
    model = LlamaForCausalLM(cfg)
    hf: dict[str, torch.Tensor] = {}
    hf["model.embed_tokens.weight"] = sd["embedding.word_embeddings.weight"]
    hf["lm_head.weight"] = sd["output_layer.weight"]
    hf["model.norm.weight"] = sd["decoder.final_layernorm.weight"]
    for i in range(NUM_LAYERS):
        p = f"decoder.layers.{i}."
        h = f"model.layers.{i}."
        qw, kw, vw = _split_qkv(sd[p + "self_attention.linear_qkv.weight"])
        qb, kb, vb = _split_qkv(sd[p + "self_attention.linear_qkv.bias"])
        hf[h + "self_attn.q_proj.weight"] = qw
        hf[h + "self_attn.k_proj.weight"] = kw
        hf[h + "self_attn.v_proj.weight"] = vw
        hf[h + "self_attn.q_proj.bias"] = qb
        hf[h + "self_attn.k_proj.bias"] = kb
        hf[h + "self_attn.v_proj.bias"] = vb
        hf[h + "self_attn.o_proj.weight"] = sd[p + "self_attention.linear_proj.weight"]
        hf[h + "self_attn.o_proj.bias"] = sd[p + "self_attention.linear_proj.bias"]
        hf[h + "input_layernorm.weight"] = sd[p + "self_attention.linear_qkv.layer_norm_weight"]
        hf[h + "post_attention_layernorm.weight"] = sd[p + "mlp.linear_fc1.layer_norm_weight"]
        hf[h + "mlp.gate_proj.weight"] = sd[p + "mlp.linear_fc1.weight_w"]
        hf[h + "mlp.gate_proj.bias"] = sd[p + "mlp.linear_fc1.bias_w"]
        hf[h + "mlp.up_proj.weight"] = sd[p + "mlp.linear_fc1.weight_v"]
        hf[h + "mlp.up_proj.bias"] = sd[p + "mlp.linear_fc1.bias_v"]
        hf[h + "mlp.down_proj.weight"] = sd[p + "mlp.linear_fc2.weight"]
        hf[h + "mlp.down_proj.bias"] = sd[p + "mlp.linear_fc2.bias"]
    model.load_state_dict(hf, strict=False)
    model = model.to(torch.bfloat16)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir), safe_serialization=True)
    return out_dir


def ensure_backbone_hf(variant_dir: Path, *, log_event: LogFn | None = None) -> Path:
    """Return the HF backbone directory, running the distcp -> HF conversion once if needed."""
    variant_dir = Path(variant_dir)
    backbone_hf = variant_dir / "backbone_hf"
    if (backbone_hf / "config.json").is_file():
        return backbone_hf
    distcp_dir = variant_dir / "backbone" / "iter_0036000"
    if not distcp_dir.is_dir():
        raise ConfigError(
            f"Shao backbone not found. Expected converted HF at {backbone_hf} or Megatron distcp "
            f"at {distcp_dir}. Download liujiafeng/Shao-MusicGeneration-v1.0 into {variant_dir}."
        )

    def _log(msg: str) -> None:
        if log_event is not None:
            log_event("info", "convert", msg, None)

    _log(f"Converting Shao backbone distcp -> consolidated (first run): {distcp_dir}")
    consolidated = consolidate_distcp(distcp_dir, variant_dir / "backbone_consolidated.pt")
    _log(f"Converting consolidated -> HF Llama backbone: {backbone_hf}")
    consolidated_to_hf(consolidated, backbone_hf)
    _log(f"Shao backbone_hf ready: {backbone_hf}")
    return backbone_hf
