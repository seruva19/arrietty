"""Hugging Face interface for HeartCodec waveform encoding and decoding."""

from transformers.modeling_utils import PreTrainedModel
import json
from pathlib import Path
from copy import deepcopy

from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
import torch

from .configuration_heartcodec import HeartCodecConfig
from .models.decoder import HeartCodecDecoder, _load_legacy_decoder_state_dict
from .models.encoder import HeartCodecEncoder


_LEGACY_RVQ_INITTED_KEYS = {
    f"decoder.flow_matching.vq_embed.layers.{index}._codebook.initted"
    for index in range(8)
}


def _only_legacy_rvq_initted_mismatches(mismatched, checkpoint_shapes, model_shapes):
    """Recognize only the released checkpoint's eight scalar/one-element flags."""
    if not mismatched:
        return True
    keys = []
    for item in mismatched:
        if isinstance(item, str):
            keys.append(item)
            continue
        if not isinstance(item, (tuple, list)) or len(item) < 3:
            return False
        key, checkpoint_shape, model_shape = item[:3]
        if {tuple(checkpoint_shape), tuple(model_shape)} != {(), (1,)}:
            return False
        keys.append(key)
    return (
        len(keys) == len(_LEGACY_RVQ_INITTED_KEYS)
        and set(keys) == _LEGACY_RVQ_INITTED_KEYS
        and checkpoint_shapes == {key: (1,) for key in _LEGACY_RVQ_INITTED_KEYS}
        and model_shapes == {key: () for key in _LEGACY_RVQ_INITTED_KEYS}
    )


def _released_rvq_initted_shapes(model, decoder_path, *, revision, token, local_files_only):
    """Read the eight released flag shapes from safetensors metadata, without tensors."""
    from safetensors import safe_open

    directory = Path(decoder_path)

    def resolve(filename):
        if directory.is_dir():
            path = directory / filename
            if not path.is_file():
                raise FileNotFoundError(path)
            return path
        return Path(hf_hub_download(
            str(decoder_path), filename, revision=revision, token=token,
            local_files_only=local_files_only,
        ))

    index = json.loads(resolve("model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict):
        raise ValueError("HeartCodec safetensors index has no weight_map.")
    checkpoint_shapes = {}
    shards = {}
    for key in _LEGACY_RVQ_INITTED_KEYS:
        source_key = key if key in weight_map else key.removeprefix("decoder.")
        shard_name = weight_map.get(source_key)
        if not isinstance(shard_name, str):
            raise ValueError(f"HeartCodec checkpoint lacks released RVQ flag {key}.")
        shard = shards.setdefault(shard_name, resolve(shard_name))
        with safe_open(shard, framework="pt", device="cpu") as handle:
            checkpoint_shapes[key] = tuple(handle.get_slice(source_key).get_shape())
    buffers = dict(model.named_buffers())
    model_shapes = {
        key: tuple(buffers[key].shape)
        for key in _LEGACY_RVQ_INITTED_KEYS
        if key in buffers
    }
    return checkpoint_shapes, model_shapes


class HeartCodec(PreTrainedModel):
    config_class = HeartCodecConfig
    _checkpoint_conversion_mapping = {
        r"^flow_matching\.": "decoder.flow_matching.",
        r"^scalar_model\.": "decoder.scalar_model.",
    }

    def __init__(self, config: HeartCodecConfig):
        super().__init__(config)
        self.decoder = HeartCodecDecoder(config)
        self.encoder = (
            HeartCodecEncoder(config.encoder_config)
            if config.encoder_config is not None else None
        )
        self.sample_rate = config.sample_rate
        self.register_load_state_dict_pre_hook(_load_legacy_decoder_state_dict)
        self.post_init()

    @property
    def flow_matching(self):
        """Compatibility alias for the released decoder interface."""
        return self.decoder.flow_matching

    @property
    def scalar_model(self):
        """Compatibility alias for the released decoder interface."""
        return self.decoder.scalar_model

    @classmethod
    def from_encoder_decoder_pretrained(
        cls, decoder_path, encoder_path, *, encoder_revision=None,
        revision=None, token=None, local_files_only=False, **kwargs
    ):
        """Load the released decoder and a separate encoder-only checkpoint.

        Paths may be local directories or Hugging Face model IDs. The encoder
        shares the decoder's RVQ; no second quantizer is created. Move the returned
        model to the desired device after loading. Use FP32 for reconstruction.
        """
        if kwargs.pop("output_loading_info", False):
            raise ValueError("This loader validates loading internally and returns a model.")
        # The released decoder stores ResidualVQ's boolean ``initted`` buffers as
        # shape [1], while some supported vector-quantize-pytorch releases create
        # them as scalars. Permit only that representation difference; every
        # parameter and all other buffers remain strict.
        model, info = cls.from_pretrained(
            decoder_path, revision=revision, token=token,
            local_files_only=local_files_only, output_loading_info=True,
            ignore_mismatched_sizes=True, **kwargs
        )
        missing_keys = set(info.get("missing_keys") or [])
        unexpected_keys = set(info.get("unexpected_keys") or [])
        if (
            missing_keys
            and all(k.startswith(("decoder.flow_matching.", "decoder.scalar_model.")) for k in missing_keys)
            and (not unexpected_keys or all(k.startswith(("flow_matching.", "scalar_model.")) for k in unexpected_keys))
        ):
            # Transformers 5 skips register_load_state_dict_pre_hook during from_pretrained;
            # reload the exact decoder state dict directly with legacy prefix mapping.
            dec_dir = Path(decoder_path)
            sf_file = dec_dir / "model.safetensors"
            index_file = dec_dir / "model.safetensors.index.json"
            if sf_file.is_file():
                from safetensors.torch import load_file as _sf_load
                raw_sd = _sf_load(str(sf_file), device="cpu")
            elif index_file.is_file():
                from safetensors.torch import load_file as _sf_load
                weight_map = json.loads(index_file.read_text(encoding="utf-8")).get("weight_map", {})
                raw_sd = {}
                for shard_name in sorted(set(weight_map.values())):
                    raw_sd.update(_sf_load(str(dec_dir / shard_name), device="cpu"))
            else:
                raw_sd = torch.load(str(dec_dir / "pytorch_model.bin"), map_location="cpu", weights_only=True)
            remapped = {}
            model_sd = model.state_dict()
            for k, v in raw_sd.items():
                nk = f"decoder.{k}" if k.startswith(("flow_matching.", "scalar_model.")) else k
                if nk in _LEGACY_RVQ_INITTED_KEYS and nk in model_sd and tuple(v.shape) != tuple(model_sd[nk].shape):
                    v = v.reshape(model_sd[nk].shape)
                remapped[nk] = v
            model.load_state_dict(remapped, strict=True)
            info["missing_keys"] = []
            info["unexpected_keys"] = []
        mismatched = info.get("mismatched_keys") or []
        checkpoint_shapes, model_shapes = _released_rvq_initted_shapes(
            model, decoder_path, revision=revision, token=token,
            local_files_only=local_files_only,
        ) if mismatched else ({}, {})
        if (info.get("missing_keys") or info.get("unexpected_keys")
                or info.get("error_msgs")
                or not _only_legacy_rvq_initted_mismatches(
                    mismatched, checkpoint_shapes, model_shapes
                )):
            raise ValueError(f"Decoder checkpoint did not load strictly: {info}")
        if mismatched:
            buffers = dict(model.named_buffers())
            for key in _LEGACY_RVQ_INITTED_KEYS:
                buffers[key].fill_(True)
        if model.encoder is not None:
            raise ValueError("decoder_path must point to a decoder-only checkpoint.")

        def resolve(filename):
            directory = Path(encoder_path)
            if directory.is_dir():
                path = directory / filename
                if not path.is_file():
                    raise FileNotFoundError(path)
                return str(path)
            return hf_hub_download(
                str(encoder_path), filename, revision=encoder_revision,
                token=token, local_files_only=local_files_only,
            )

        with open(resolve("encoder_config.json"), encoding="utf-8") as stream:
            encoder_config = json.load(stream)
        state = load_file(resolve("encoder.safetensors"), device="cpu")
        if not state or any(not key.startswith("encoder.") for key in state):
            raise ValueError("Encoder checkpoint must contain only encoder.* tensors.")
        encoder = HeartCodecEncoder(encoder_config)
        encoder.load_state_dict(
            {key[len("encoder."):]: value for key, value in state.items()}, strict=True
        )
        decoder_parameter = next(model.decoder.parameters())
        model.encoder = encoder.to(device=decoder_parameter.device, dtype=decoder_parameter.dtype)
        model.config.encoder_config = deepcopy(encoder_config)
        return model.eval()

    @staticmethod
    def _fix_state_dict_key_on_load(key):
        # Existing packaged checkpoints stored the decoder at the model root.
        key, changed = PreTrainedModel._fix_state_dict_key_on_load(key)
        if key.startswith(("flow_matching.", "scalar_model.")):
            return "decoder." + key, True
        return key, changed

    def tokenize(self, waveform, sample_rate, *, batch_size=1):
        """Encode float audio ``[samples]`` or ``[channels, samples]`` into RVQ tokens.

        Mono and stereo inputs at any positive integer sample rate are accepted.
        Returns CPU int64 ``[num_quantizers, frames]`` at 12.5 Hz. Requires a complete
        checkpoint in evaluation mode; ``batch_size`` controls encoder chunks.
        """
        if self.encoder is None:
            raise RuntimeError(
                "This HeartCodec checkpoint only supports decoding. "
                "Use HeartCodec.from_encoder_decoder_pretrained() with "
                "HeartCodec-oss-encoder to tokenize waveforms."
            )
        return self.encoder.tokenize(
            waveform, sample_rate, self.decoder.quantizer, batch_size=batch_size
        )

    def detokenize(
        self,
        codes,
        duration=29.76,
        num_steps=10,
        disable_progress=False,
        guidance_scale=1.25,
    ):
        """Decode ``[num_quantizers, frames]`` tokens into a CPU stereo waveform."""
        return self.decoder.detokenize(
            codes,
            duration=duration,
            num_steps=num_steps,
            disable_progress=disable_progress,
            guidance_scale=guidance_scale,
        )
