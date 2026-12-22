from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


_CHILD_CODE = r'''
import importlib.abc
import socket
import sys
import urllib.request
import wave
from pathlib import Path
from types import SimpleNamespace

blocked = (
    'arrietty.training.songbloom_support',
    'arrietty.vendors.songbloom.g2p',
    'arrietty.vendors.songbloom.models',  # Includes the sampler and conditioners.
    'cn_zh_g2p',
    'g2p_en',
    'peft',
    'dac',
)

def blocked_name(fullname):
    return any(fullname == name or fullname.startswith(name + '.') for name in blocked)

assert not any(blocked_name(name) for name in sys.modules)
blocked_attempts = []

class BlockHeavy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if blocked_name(fullname):
            blocked_attempts.append(fullname)
            raise AssertionError(f'unexpected heavy import: {fullname}')
        return None

sys.meta_path.insert(0, BlockHeavy())
network_attempts = []

def deny_network(*args, **kwargs):
    network_attempts.append(True)
    raise AssertionError('unexpected network access')

socket.socket.connect = deny_network
socket.socket.connect_ex = deny_network
socket.socket.sendto = deny_network
if hasattr(socket.socket, 'sendmsg'):
    socket.socket.sendmsg = deny_network
socket.create_connection = deny_network
socket.getaddrinfo = deny_network
socket.gethostbyname = deny_network
socket.gethostbyname_ex = deny_network
urllib.request.urlopen = deny_network

import torch
from arrietty.config import ConfigError
import arrietty.training.songbloom_generate as generate

root = Path(sys.argv[1])
home = Path(sys.argv[2])
device = torch.device('cpu')
explicit = root / 'explicit.wav'
legacy = root / 'legacy.wav'

def write_wav(path, rate, sample):
    with wave.open(str(path), 'wb') as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(sample.to_bytes(2, 'little', signed=True) * 16)

write_wav(explicit, 8000, 8192)
write_wav(legacy, 16000, -8192)
explicit_wave = torch.full((1, 16), 0.25)
legacy_wave = torch.full((1, 16), -0.25)
calls = []

# Preserve the existing audio-loader monkeypatch point without requiring a
# particular torchaudio decoding backend in this import regression.
def load(path):
    calls.append(path)
    if path == str(explicit):
        return explicit_wave, 8000
    if path == str(legacy):
        return legacy_wave, 16000
    raise AssertionError(f'unexpected audio path: {path}')

generate.torchaudio.load = load
prompt = generate._load_style_prompt(explicit, str(legacy), 16000, device)
expected = generate.torchaudio.functional.resample(explicit_wave, 8000, 16000)
assert tuple(prompt.shape) == (1, 32)
assert prompt.device == device
assert torch.allclose(prompt, expected)
assert calls == [str(explicit)]

calls.clear()
prompt = generate._load_style_prompt(None, str(legacy), 16000, device)
assert torch.equal(prompt, legacy_wave)
assert calls == [str(legacy)]

calls.clear()
missing = root / 'missing.wav'
try:
    generate._load_style_prompt(missing, str(legacy), 16000, device)
except ConfigError as exc:
    assert str(exc) == f'SongBloom reference audio does not exist: {missing}'
else:
    raise AssertionError('missing explicit reference did not raise ConfigError')
assert not calls

silence = generate._load_style_prompt(None, 'ordinary text', 16000, device)
assert tuple(silence.shape) == (1, 16000)
assert silence.device == device
assert torch.count_nonzero(silence).item() == 0
assert not calls

missing_adapter = root / 'missing-adapter'
for adapter, expected_error in (
    (missing_adapter, f'eval.adapter_path must be a PEFT adapter directory: {missing_adapter}'),
):
    config = SimpleNamespace(eval=SimpleNamespace(adapter_path=adapter))
    try:
        generate.generate_songbloom(
            config, run_dir=root, log_event=lambda *args: None, update_metrics=lambda *args: None,
        )
    except ConfigError as exc:
        assert str(exc) == expected_error
    else:
        raise AssertionError('invalid adapter did not raise ConfigError')

assert not blocked_attempts, blocked_attempts
assert not network_attempts
assert not any(blocked_name(name) for name in sys.modules)
assert not list(home.rglob('*nltk*'))
'''


def test_songbloom_audio_helper_import_is_offline_and_model_free(tmp_path: Path) -> None:
    home = tmp_path / 'home'
    home.mkdir()
    env = os.environ.copy()
    env['HOME'] = str(home)
    env['USERPROFILE'] = str(home)
    env['NLTK_DATA'] = str(home / 'nltk_data')
    env['XDG_CACHE_HOME'] = str(home / '.cache')
    env.pop('PYTHONOPTIMIZE', None)
    source_dir = str(Path(__file__).resolve().parents[1] / 'src')
    env['PYTHONPATH'] = os.pathsep.join(
        part for part in (source_dir, env.get('PYTHONPATH', '')) if part
    )
    result = subprocess.run(
        [sys.executable, '-c', _CHILD_CODE, str(tmp_path), str(home)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
