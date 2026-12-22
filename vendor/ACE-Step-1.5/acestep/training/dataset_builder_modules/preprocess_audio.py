import torchaudio


def load_audio_stereo(audio_path: str, target_sample_rate: int, max_duration: float, observer=None):
    """Load audio, resample, convert to stereo, and truncate."""
    decoder = torchaudio.load
    audio, sr = decoder(audio_path)
    input_channels = int(audio.shape[0])
    resampler_name = 'not_applied'

    if sr != target_sample_rate:
        resampler = torchaudio.transforms.Resample(sr, target_sample_rate)
        resampler_type = type(resampler)
        resampler_name = f'{resampler_type.__module__}.{resampler_type.__qualname__}'
        audio = resampler(audio)

    if audio.shape[0] == 1:
        audio = audio.repeat(2, 1)
    elif audio.shape[0] > 2:
        audio = audio[:2, :]

    max_samples = int(max_duration * target_sample_rate)
    truncated = audio.shape[1] > max_samples
    if truncated:
        audio = audio[:, :max_samples]

    if observer is not None:
        module = getattr(decoder, '__module__', None)
        name = getattr(decoder, '__qualname__', None)
        observer({
            'input_sample_rate': int(sr),
            'input_channels': input_channels,
            'output_sample_rate': int(target_sample_rate),
            'channel_policy': ('duplicate_mono' if input_channels == 1 else
                               'stereo' if input_channels == 2 else 'first_two'),
            'decoder': f'{module}.{name}' if module and name else None,
            'resampler': resampler_name,
            'crop': {'mode': 'fixed' if truncated else 'none',
                     'start': 0, 'length': int(audio.shape[1])},
        })

    return audio, sr
