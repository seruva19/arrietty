# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Legacy checkpoint conversion and export helpers.
"""

from pathlib import Path
import typing as tp

from omegaconf import OmegaConf, DictConfig
import torch

from audiocraft import __version__


def _load_checkpoint(path: tp.Union[Path, str]) -> tp.Dict[str, tp.Any]:
    pkg = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(pkg, dict):
        raise ValueError("AudioCraft legacy export checkpoint must be a dictionary")
    return pkg


def _tensor_state(value: tp.Any, label: str) -> tp.Dict[str, torch.Tensor]:
    if (not isinstance(value, dict) or not value
            or any(not isinstance(key, str) or not isinstance(tensor, torch.Tensor)
                   for key, tensor in value.items())):
        raise ValueError(f"AudioCraft {label} must be a nonempty string-to-tensor mapping")
    return value


def _clean_lm_cfg(cfg: DictConfig):
    OmegaConf.set_struct(cfg, False)
    cfg['transformer_lm']['card'] = 2048
    n_q = 4
    stereo_cfg = getattr(cfg, 'interleave_stereo_codebooks', None)
    if stereo_cfg is not None and stereo_cfg.use:
        if 'downsample' in stereo_cfg:
            del stereo_cfg['downsample']
        n_q = 8
    cfg['transformer_lm']['n_q'] = n_q
    # Experimental params no longer supported.
    bad_params = ['spectral_norm_attn_iters', 'spectral_norm_ff_iters',
                  'residual_balancer_attn', 'residual_balancer_ff', 'layer_drop']
    for name in bad_params:
        del cfg['transformer_lm'][name]
    OmegaConf.set_struct(cfg, True)
    return cfg


def export_encodec(checkpoint_path: tp.Union[Path, str], out_file: tp.Union[Path, str]):
    pkg = _load_checkpoint(checkpoint_path)
    if (not isinstance(pkg.get('ema'), dict)
            or not isinstance(pkg['ema'].get('state'), dict)
            or 'model' not in pkg['ema']['state']
            or 'xp.cfg' not in pkg):
        raise ValueError("AudioCraft legacy EnCodec checkpoint is missing ema.state.model or xp.cfg")
    new_pkg = {
        'best_state': _tensor_state(pkg['ema']['state']['model'], 'legacy EnCodec model state'),
        'xp.cfg': OmegaConf.to_yaml(pkg['xp.cfg']),
        # The following params were NOT exported for the first release of MusicGen.
        'version': __version__,
        'exported': True,
    }
    Path(out_file).parent.mkdir(exist_ok=True, parents=True)
    torch.save(new_pkg, out_file)
    return out_file


def export_lm(checkpoint_path: tp.Union[Path, str], out_file: tp.Union[Path, str]):
    pkg = _load_checkpoint(checkpoint_path)
    if 'xp.cfg' not in pkg or 'fsdp_best_state' not in pkg or 'best_state' not in pkg:
        raise ValueError("AudioCraft legacy LM checkpoint is missing required state")
    if pkg['fsdp_best_state']:
        if not isinstance(pkg['fsdp_best_state'], dict) or 'model' not in pkg['fsdp_best_state']:
            raise ValueError("AudioCraft legacy FSDP best state is invalid")
        best_state = pkg['fsdp_best_state']['model']
    else:
        if not isinstance(pkg['best_state'], dict) or 'model' not in pkg['best_state']:
            raise ValueError("AudioCraft legacy best state is invalid")
        best_state = pkg['best_state']['model']
    best_state = _tensor_state(best_state, 'legacy LM model state')
    new_pkg = {
        'best_state': best_state,
        'xp.cfg': OmegaConf.to_yaml(_clean_lm_cfg(pkg['xp.cfg'])),
        # The following params were NOT exported for the first release of MusicGen.
        'version': __version__,
        'exported': True,
    }
    Path(out_file).parent.mkdir(exist_ok=True, parents=True)
    torch.save(new_pkg, out_file)
    return out_file
