import importlib
import json
import struct
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip('torch')
torchaudio = pytest.importorskip('torchaudio')

from arrietty.training.acestep_cache_pipeline import FileSnapshot, capture_audio_boundary
from arrietty.training.acestep_cache_producer import AceStepBoundaryObserver
from arrietty.training.cache_evidence import input_tree_sha256


def _run(tmp_path, monkeypatch, *, mutate=False, use_observer=True):
    vendor = Path(__file__).resolve().parents[1] / 'vendor' / 'ACE-Step-1.5'
    monkeypatch.syspath_prepend(str(vendor))
    producer = importlib.import_module('acestep.training_v2.preprocess')
    loaders = importlib.import_module('acestep.training_v2.model_loader')
    token_calls = []

    class Posterior:
        def __init__(self, mean):
            self.mean = mean

        def sample(self, generator=None):
            return self.mean + torch.randn(
                self.mean.shape, generator=generator, device=self.mean.device, dtype=self.mean.dtype
            ) * 0.01

    class VAE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(()))

        @property
        def dtype(self):
            return self.weight.dtype

        def encode(self, audio):
            if mutate:
                audio.add_(1)
            return SimpleNamespace(latent_dist=Posterior(audio[:, :1, :].repeat(1, 64, 1)))

    class Tokenizer:
        def __call__(self, text, *, padding, max_length, truncation, return_tensors):
            ids = torch.zeros(1, max_length, dtype=torch.long)
            values = [ord(char) % 127 for char in text[:max_length]]
            if values:
                ids[0, :len(values)] = torch.tensor(values)
            mask = (ids != 0).long()
            token_calls.append((text, {'input_ids': ids.clone(), 'attention_mask': mask.clone()}))
            return SimpleNamespace(input_ids=ids, attention_mask=mask)

    class TextEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(()))

        def embed_tokens(self, ids):
            return torch.nn.functional.one_hot(ids % 8, num_classes=8).to(self.weight.dtype)

        def forward(self, ids):
            return SimpleNamespace(last_hidden_state=self.embed_tokens(ids))

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(()))

        def encoder(self, *, text_hidden_states, text_attention_mask, **_kwargs):
            return text_hidden_states, text_attention_mask

    monkeypatch.setattr(loaders, 'load_vae', lambda *_a, **_k: VAE())
    monkeypatch.setattr(loaders, 'load_text_encoder', lambda *_a, **_k: (Tokenizer(), TextEncoder()))
    monkeypatch.setattr(loaders, 'load_silence_latent', lambda *_a, **_k: torch.zeros(1, 256, 64))
    monkeypatch.setattr(loaders, 'load_decoder_for_training', lambda *_a, **_k: Model())
    monkeypatch.setattr(loaders, 'unload_models', lambda *_a: None)

    audio_path = tmp_path / 'clip.wav'
    with wave.open(str(audio_path), 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(48000)
        handle.writeframes(struct.pack('<160h', *range(160)))
    dataset = tmp_path / 'dataset.json'
    dataset.write_text(json.dumps({
        'metadata': {'tag_position': 'prepend', 'genre_ratio': 0, 'custom_tag': 'tag'},
        'samples': [{'audio_path': str(audio_path), 'caption': 'music', 'lyrics': '[Instrumental]'}],
    }), encoding='utf-8')
    observer = AceStepBoundaryObserver() if use_observer else None
    before_rng = torch.get_rng_state().clone()
    result = producer.preprocess_audio_files(
        audio_dir=None, output_dir=str(tmp_path / 'tensors'), checkpoint_dir=str(tmp_path),
        variant='base', dataset_json=str(dataset), device='cpu', precision='fp32',
        max_duration=0.002, vae_sampling_seed=77, vae_chunk_size=64, vae_overlap=16,
        boundary_observer=observer,
    )
    assert torch.equal(before_rng, torch.get_rng_state())
    return observer, result, audio_path, token_calls


def test_actual_entrypoint_observes_consumed_boundaries(tmp_path, monkeypatch):
    observer, result, audio_path, token_calls = _run(tmp_path, monkeypatch)
    assert result['processed'] == result['total'] == 1 and result['failed'] == 0
    assert observer.sources[0] == FileSnapshot.capture(audio_path)
    transform = observer.transforms[0]
    assert transform['input_sample_rate'] == transform['output_sample_rate'] == 48000
    assert transform['input_channels'] == 1 and transform['channel_policy'] == 'duplicate_mono'
    assert transform['resampler'] == 'not_applied'
    assert transform['crop'] == {'mode': 'fixed', 'start': 0, 'length': 96}

    decoded, _ = torchaudio.load(str(audio_path))
    expected = decoded.repeat(2, 1)[:, :96].unsqueeze(0).to(
        device='cpu', dtype=torch.float32, copy=True
    ).contiguous()
    expected_receipt, expected_snapshot = capture_audio_boundary(expected)
    expected_snapshot.assert_unchanged()
    assert observer.audio[0] == expected_receipt
    assert [(item['start'], item['end']) for item in observer.chunks[0]] == [
        (0, 48), (16, 80), (48, 96),
    ]

    assert len(token_calls) == 2
    for kind, (prompt, tree) in zip(('text', 'lyrics'), token_calls):
        token = observer.tokens[0][kind]
        assert token['prompt'] == prompt
        assert token['sha256'] == input_tree_sha256(tree)
        assert token['kwargs']['padding'] == 'max_length'
        assert token['kwargs']['truncation'] is True
        assert token['kwargs']['return_tensors'] == 'pt'
    assert observer.tokens[0]['text']['kwargs']['max_length'] == 256
    assert observer.tokens[0]['lyrics']['kwargs']['max_length'] == 512
    assert observer.tokens[0]['lyrics']['prompt'] == '[Instrumental]'

    tile = observer.tile_events[0][0]
    assert tile['mode'] == 'tiled' and tile['chunk_samples'] == 64 and tile['overlap_samples'] == 16
    events = observer.sample_events[0]
    assert [event['phase'] for event in events] == ['before', 'after'] * 3
    assert events[0]['seed'] == tile['seed']
    assert events[0]['rng_state_sha256'] == tile['rng_state_sha256']
    assert events[0]['rng_device'] == 'cpu'
    assert events[0]['rng_state_sha256'] != events[1]['rng_state_sha256']

    payload = torch.load(tmp_path / 'tensors' / 'clip.pt', map_location='cpu', weights_only=True)
    assert tuple(payload['target_latents'].shape) == (96, 64)
    assert tuple(payload['context_latents'].shape) == (96, 128)
    assert not (tmp_path / 'tensors' / 'manifest.json').exists()


def test_mutated_vae_input_fails_seeded_run(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match='Incomplete seeded preprocessing'):
        _run(tmp_path, monkeypatch, mutate=True)
    assert not (tmp_path / 'tensors' / 'clip.pt').exists()


def test_no_observer_retains_legacy_output(tmp_path, monkeypatch):
    observer, result, _audio_path, _token_calls = _run(tmp_path, monkeypatch, use_observer=False)
    assert observer is None and result['processed'] == 1 and result['failed'] == 0
    assert (tmp_path / 'tensors' / 'clip.pt').is_file()
    assert not (tmp_path / 'tensors' / 'clip.tmp.pt').exists()
