# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Utility to export a training checkpoint to a lightweight release checkpoint.
"""

from pathlib import Path
import typing as tp

from omegaconf import OmegaConf
import torch

from audiocraft import __version__


def _load_checkpoint(path: tp.Union[Path, str]) -> tp.Dict[str, tp.Any]:
    pkg = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(pkg, dict):
        raise ValueError("AudioCraft export checkpoint must be a dictionary")
    return pkg


def _tensor_state(value: tp.Any, label: str) -> tp.Dict[str, torch.Tensor]:
    if (not isinstance(value, dict) or not value
            or any(not isinstance(key, str) or not isinstance(tensor, torch.Tensor)
                   for key, tensor in value.items())):
        raise ValueError(f"AudioCraft {label} must be a nonempty string-to-tensor mapping")
    return value


def export_encodec(checkpoint_path: tp.Union[Path, str], out_file: tp.Union[Path, str]):
    """Export only the best state from the given EnCodec checkpoint. This
    should be used if you trained your own EnCodec model.
    """
    pkg = _load_checkpoint(checkpoint_path)
    if not isinstance(pkg.get('best_state'), dict) or 'model' not in pkg['best_state'] or 'xp.cfg' not in pkg:
        raise ValueError("AudioCraft EnCodec checkpoint is missing best_state.model or xp.cfg")
    new_pkg = {
        'best_state': _tensor_state(pkg['best_state']['model'], 'EnCodec model state'),
        'xp.cfg': OmegaConf.to_yaml(pkg['xp.cfg']),
        'version': __version__,
        'exported': True,
    }
    Path(out_file).parent.mkdir(exist_ok=True, parents=True)
    torch.save(new_pkg, out_file)
    return out_file


def export_pretrained_compression_model(pretrained_encodec: str, out_file: tp.Union[Path, str]):
    """Export a compression model (potentially EnCodec) from a pretrained model.
    This is required for packaging the audio tokenizer along a MusicGen or AudioGen model.
    Do not include the //pretrained/ prefix. For instance if you trained a model
    with `facebook/encodec_32khz`, just put that as a name. Same for `dac_44khz`.

    In that case, this will not actually include a copy of the model, simply the reference
    to the model used.
    """
    if Path(pretrained_encodec).exists():
        pkg = _load_checkpoint(pretrained_encodec)
        required = {'best_state', 'xp.cfg', 'version', 'exported'}
        if not required <= pkg.keys() or pkg['exported'] is not True:
            raise ValueError("AudioCraft compression export has an invalid schema")
        _tensor_state(pkg['best_state'], 'compression model state')
    else:
        pkg = {
            'pretrained': pretrained_encodec,
            'exported': True,
            'version': __version__,
        }
    Path(out_file).parent.mkdir(exist_ok=True, parents=True)
    torch.save(pkg, out_file)


def export_lm(checkpoint_path: tp.Union[Path, str], out_file: tp.Union[Path, str]):
    """Export only the best state from the given MusicGen or AudioGen checkpoint.
    """
    pkg = _load_checkpoint(checkpoint_path)
    if 'xp.cfg' not in pkg or 'fsdp_best_state' not in pkg or 'best_state' not in pkg:
        raise ValueError("AudioCraft LM checkpoint is missing required state")
    if pkg['fsdp_best_state']:
        if not isinstance(pkg['fsdp_best_state'], dict) or 'model' not in pkg['fsdp_best_state']:
            raise ValueError("AudioCraft FSDP best state is invalid")
        best_state = pkg['fsdp_best_state']['model']
    else:
        if not isinstance(pkg['best_state'], dict) or 'model' not in pkg['best_state']:
            raise ValueError("AudioCraft best state is invalid")
        best_state = pkg['best_state']['model']
    best_state = _tensor_state(best_state, 'LM model state')
    new_pkg = {
        'best_state': best_state,
        'xp.cfg': OmegaConf.to_yaml(pkg['xp.cfg']),
        'version': __version__,
        'exported': True,
    }

    Path(out_file).parent.mkdir(exist_ok=True, parents=True)
    torch.save(new_pkg, out_file)
    return out_file
