"""Importing vendored Llambada and assembling its frozen tokenizers and stage transformers.

The vendored tree imports generic top-level names - `models`, `utils`, and, through
LAION-CLAP's own `sys.path` edit, `hook` and `clap_module` - which collide with anything
else that uses those names, including the pip `laion_clap` package. Everything runs inside
`vendor_context`, which removes those modules, puts this tree first, and restores the
previous modules afterwards.
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from arrietty.config import ConfigError, RunConfig
from arrietty.configs.llambada import (
    CODEBOOK_SIZE,
    COARSE_ARCHITECTURE,
    MERT_EMBED_LAYER,
    MERT_HOP,
    MERT_SAMPLE_RATE,
    NUM_CLAP_QUANTIZERS,
    NUM_COARSE_QUANTIZERS,
    SEMANTIC_ARCHITECTURE,
)
from arrietty.assets.llambada import (
    CLAP_CHECKPOINT,
    COARSE_CHECKPOINT,
    KMEANS_CENTERS,
    RVQ_CHECKPOINT,
    SEMANTIC_CHECKPOINT,
    mert_dir,
    variant_dir,
)

_TOP_LEVEL = frozenset({"models", "utils", "hook", "clap_module", "data", "configs", "encoders", "trainer"})


def vendor_root(config: RunConfig) -> Path:
    vendor = config.trainer.vendor_repo
    if vendor is None or not (vendor / "models" / "Llambada" / "builder.py").is_file():
        raise ConfigError("Llambada requires trainer.vendor_repo to point at vendor/Llambada")
    return vendor


@contextmanager
def vendor_context(vendor: Path, roberta: Path | None = None) -> Iterator[Any]:
    """Import the vendored tree in isolation; map `roberta-base` to a pinned local copy."""
    import types

    saved = {name: module for name, module in sys.modules.items() if name.split(".")[0] in _TOP_LEVEL}
    for name in saved:
        sys.modules.pop(name)
    original_path = list(sys.path)
    sys.path[:0] = [str(vendor), str(vendor / "models" / "base" / "tokenizers" / "laion_clap")]

    restore_pretrained: list[tuple[Any, Any]] = []
    if roberta is not None:
        from transformers import RobertaModel, RobertaTokenizer

        for cls in (RobertaModel, RobertaTokenizer):
            original = cls.from_pretrained.__func__

            def pinned(klass, name, *args, _original=original, **kwargs):
                if name == "roberta-base":
                    name = str(roberta)
                return _original(klass, name, *args, **kwargs)

            restore_pretrained.append((cls, original))
            cls.from_pretrained = classmethod(pinned)
    try:
        from models.base.cond_transformers.build_transformer import create_coarse_transformer, create_semantic_transformer
        from models.base.tokenizers.clap_quantized import create_clap_quantized
        from models.base.tokenizers.encodec_wrapper import create_encodec_24khz
        from models.base.tokenizers.mert import HfHubertWithKmeans
        from models.Llambada.stages.coarse_stage import CoarseStage
        from models.Llambada.stages.semantic_stage import SemanticStage
        import clap_module
        import utils as vendored_utils

        yield types.SimpleNamespace(
            create_semantic_transformer=create_semantic_transformer,
            create_coarse_transformer=create_coarse_transformer,
            create_clap_quantized=create_clap_quantized,
            create_encodec_24khz=create_encodec_24khz,
            HfHubertWithKmeans=HfHubertWithKmeans,
            SemanticStage=SemanticStage,
            CoarseStage=CoarseStage,
            clap_module_file=Path(clap_module.__file__).resolve(),
            utils=vendored_utils,
            root=vendor,
        )
    finally:
        for cls, original in restore_pretrained:
            cls.from_pretrained = classmethod(original)
        for name in [name for name in sys.modules if name.split(".")[0] in _TOP_LEVEL]:
            sys.modules.pop(name, None)
        sys.modules.update(saved)
        sys.path[:] = original_path


@contextmanager
def numpy_scalar_safe_load(path: Path) -> Iterator[None]:
    """Let one pinned checkpoint carry numpy scalars through `weights_only` loading.

    The LAION-CLAP checkpoint stores numpy scalars next to its tensors, and the vendored factory
    calls `torch.load` with no arguments - so on torch >= 2.6 it fails under the `weights_only`
    default. The answer is not `weights_only=False` (arbitrary code from a pickle): for this
    path only, and only while the context is open, numpy's scalar reconstructor and dtype
    classes are added to the allow-list. Every other file still loads strictly.
    """
    import numpy as np
    import torch

    original = torch.load
    target = Path(path).resolve()
    scalar = np.core.multiarray.scalar
    # NumPy 2 names this callable numpy._core; released checkpoints use numpy.core.
    allowed = [scalar, (scalar, "numpy.core.multiarray.scalar"), np.dtype, type(np.dtype("float64"))]

    def scoped(source: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            is_target = Path(source).resolve() == target
        except (TypeError, OSError, ValueError):
            is_target = False
        if not is_target:
            return original(source, *args, **kwargs)
        kwargs["weights_only"] = True
        with torch.serialization.safe_globals(allowed):
            return original(source, *args, **kwargs)

    torch.load = scoped
    try:
        yield
    finally:
        torch.load = original


class CentroidKMeans:
    """sklearn MiniBatchKMeans.predict, from the saved centroids - no pickle at runtime.

    `predict` assigns each row to the centroid at the smallest squared Euclidean distance,
    which matches sklearn's transform for the supported fitted state.
    """

    def __init__(self, centers: Any) -> None:
        import torch

        self.cluster_centers_ = torch.as_tensor(centers, dtype=torch.float32)
        self.n_clusters = int(self.cluster_centers_.shape[0])

    def predict(self, embeddings: Any) -> Any:
        import numpy as np
        import torch

        x = torch.as_tensor(np.asarray(embeddings), dtype=torch.float32)
        c = self.cluster_centers_
        distances = (x * x).sum(1, keepdim=True) - 2 * x @ c.T + (c * c).sum(1)[None, :]
        return distances.argmin(1).numpy()


class TransformersEncodec:
    """Llambada's EncodecWrapper interface over the Transformers EnCodec 24 kHz port.

    The interface accepts 24 kHz audio and produces codes shaped (batch, time,
    quantizers) at 6 kbps (8 of the model's 32 quantizers). `decode_from_codebook_indices`
    accepts any leading subset of the quantizers.
    """

    def __init__(self, directory: Path, bandwidth: float = 6.0) -> None:
        from transformers import EncodecModel

        import math

        self.model = EncodecModel.from_pretrained(str(directory)).eval()
        self.bandwidth = bandwidth
        config = self.model.config
        self.sample_rate = int(config.sampling_rate)
        self.output_hz = int(config.frame_rate)
        self.codebook_size = int(config.codebook_size)
        # How many quantizers a bandwidth keeps, as Transformers computes it: bits per second over
        # frames per second times bits per code. 6 kbps at 75 Hz with 1024 codes is 8.
        self.num_quantizers = int(1000 * bandwidth // (config.frame_rate * math.log2(config.codebook_size)))

    def to(self, device: Any) -> "TransformersEncodec":
        self.model.to(device)
        return self

    def eval(self) -> "TransformersEncodec":
        self.model.eval()
        return self

    def parameters(self):
        return self.model.parameters()

    def __call__(self, x: Any, return_encoded: bool = True, **_kwargs: Any) -> tuple[None, Any, None]:
        import torch

        if x.dim() == 2:
            x = x.unsqueeze(1)
        with torch.no_grad():
            codes = self.model.encode(x.float(), bandwidth=self.bandwidth).audio_codes  # (chunks, batch, q, time)
        if codes.shape[0] != 1:
            raise ConfigError(f"EnCodec 24 kHz returned {codes.shape[0]} chunks; the 24 kHz model encodes in one")
        return None, codes[0].permute(0, 2, 1).contiguous(), None

    def decode_from_codebook_indices(self, indices: Any) -> Any:
        import torch

        codes = indices.permute(0, 2, 1).unsqueeze(0)  # (1, batch, q, time)
        with torch.no_grad():
            return self.model.decode(codes, [None]).audio_values


def build_tokenizers(upstream: Any, config: RunConfig, device: Any) -> Any:
    """MERT + k-means, EnCodec 24 kHz, and CLAP + RVQ - frozen, as builder.py assembles them."""
    import types

    import torch
    from transformers import HubertModel

    root = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    for name in (CLAP_CHECKPOINT, RVQ_CHECKPOINT, KMEANS_CENTERS):
        if not (root / name).is_file():
            raise ConfigError(f"Llambada asset is missing: {root / name}")
    hubert = HubertModel.from_pretrained(str(mert_dir(config.trainer.checkpoints_dir))).eval()
    kmeans = CentroidKMeans(torch.load(str(root / KMEANS_CENTERS), map_location="cpu", weights_only=True))
    wav2vec = upstream.HfHubertWithKmeans(
        hubert=hubert, kmeans=kmeans, embed_layer=MERT_EMBED_LAYER, target_sample_hz=MERT_SAMPLE_RATE,
        seq_len_multiple_of=MERT_HOP, normalize_embeds=True, codebook_size=CODEBOOK_SIZE,
    ).to(device).eval()
    from arrietty.assets.llambada import encodec_dir

    codec = TransformersEncodec(encodec_dir(config.trainer.checkpoints_dir), bandwidth=6.0).to(device).eval()
    if codec.codebook_size != CODEBOOK_SIZE:
        raise ConfigError(f"EnCodec codebook is {codec.codebook_size}; Llambada's stages expect {CODEBOOK_SIZE}")
    with numpy_scalar_safe_load(root / CLAP_CHECKPOINT):
        clap = upstream.create_clap_quantized(
            device=str(device), enable_fusion=False, rvq_checkpoint_path=str(root / RVQ_CHECKPOINT),
            checkpoint_path=str(root / CLAP_CHECKPOINT), amodel_type="HTSAT-tiny",
            rq_num_quantizers=NUM_CLAP_QUANTIZERS, codebook_size=CODEBOOK_SIZE,
        ).to(device).eval()
    for module in (wav2vec, codec, clap):
        for parameter in module.parameters():
            parameter.requires_grad = False
    return types.SimpleNamespace(wav2vec=wav2vec, codec=codec, clap=clap)


def build_transformer(upstream: Any, config: RunConfig, stage: str) -> Any:
    import torch

    root = variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant)
    if stage == "semantic":
        dim, depth, heads = SEMANTIC_ARCHITECTURE
        transformer = upstream.create_semantic_transformer(
            dim=dim, depth=depth, heads=heads, num_clap_quantizers=NUM_CLAP_QUANTIZERS,
            semantic_codebook_size=CODEBOOK_SIZE, acoustic_codebook_size=CODEBOOK_SIZE,
            num_coarse_quantizers=NUM_COARSE_QUANTIZERS,
        )
        path = root / SEMANTIC_CHECKPOINT
    else:
        dim, depth, heads = COARSE_ARCHITECTURE
        transformer = upstream.create_coarse_transformer(
            dim=dim, depth=depth, heads=heads, semantic_codebook_size=CODEBOOK_SIZE,
            acoustic_codebook_size=CODEBOOK_SIZE, num_coarse_quantizers=NUM_COARSE_QUANTIZERS,
        )
        path = root / COARSE_CHECKPOINT
    if not path.is_file():
        raise ConfigError(f"Llambada {stage} checkpoint is missing: {path}")
    transformer.load_state_dict(torch.load(str(path), map_location="cpu", weights_only=True), strict=True)
    return transformer


def wrap_stage(upstream: Any, stage: str, transformer: Any, tokenizers: Any) -> Any:
    """The stage wrapper puts the transformer inside DataParallel; build it after any LoRA."""
    if stage == "semantic":
        return upstream.SemanticStage(
            semantic_transformer=transformer, clap=tokenizers.clap, wav2vec=tokenizers.wav2vec,
            neural_codec=tokenizers.codec, pad_id=-1, unique_consecutive=False,
            cross_entropy_loss_weights=[0.0, 0.0, 1.0], mask_prob=0.15,
        )
    return upstream.CoarseStage(
        coarse_transformer=transformer, wav2vec=tokenizers.wav2vec, neural_codec=tokenizers.codec,
        pad_id=-1, unique_consecutive=False, cross_entropy_loss_weights=[0.0, 0.0, 1.0], mask_prob=0.15,
    )


def inject_lora(config: RunConfig, transformer: Any) -> Any:
    from peft import LoraConfig, inject_adapter_in_model

    for parameter in transformer.parameters():
        parameter.requires_grad = False
    lora = LoraConfig(r=config.lora.rank, lora_alpha=config.lora.alpha, lora_dropout=config.lora.dropout,
                      bias="none", target_modules=list(config.lora.target_modules))
    inject_adapter_in_model(lora, transformer)
    return lora


def save_adapter(transformer: Any, lora: Any, path: Path, metadata: dict[str, Any]) -> None:
    import json

    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file

    from arrietty.training.lora_utils import json_ready

    path.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k, v in get_peft_model_state_dict(transformer).items()}
    save_file(state, str(path / "adapter_model.safetensors"))
    (path / "adapter_config.json").write_text(
        json.dumps({"format": "arrietty-llambada-lora-v1", "peft": json_ready(lora.to_dict()), **metadata}, indent=2),
        encoding="utf-8",
    )


def load_adapter(transformer: Any, path: Path) -> dict[str, Any]:
    import json

    from peft import LoraConfig, inject_adapter_in_model, set_peft_model_state_dict
    from safetensors.torch import load_file

    payload = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
    inject_adapter_in_model(LoraConfig(**payload["peft"]), transformer)
    result = set_peft_model_state_dict(transformer, load_file(str(path / "adapter_model.safetensors")))
    unexpected = list(getattr(result, "unexpected_keys", []) or [])
    if unexpected:
        raise ConfigError(f"Llambada adapter has tensors the model does not: {unexpected[:4]}")
    return payload
