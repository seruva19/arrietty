"""Python 3.12 worker for locally provisioned Magenta RealTime assets."""
from __future__ import annotations

import json
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

if __package__ in (None, ""):
    _script_dir = Path(__file__).resolve().parent
    sys.path[:] = [
        entry for entry in sys.path
        if entry and Path(entry).resolve() != _script_dir
    ]
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from arrietty.assets.magenta_rt import CHANNELS, FRAME_SAMPLES, SAMPLE_RATE, model_file


def _midi_frames(path: Path, frames: int):
    import mido

    events = iter(mido.MidiFile(path))
    event = next(events, None)
    event_time = event.time if event else 0
    held: set[tuple[int, int]] = set()
    for frame in range(frames):
        onsets = set()
        while event is not None and event_time < (frame + 1) / 25:
            if event.type in {"note_on", "note_off"} and event.channel != 9:
                key = event.channel, event.note
                if event.type == "note_on" and event.velocity:
                    held.add(key)
                    onsets.add(event.note)
                else:
                    held.discard(key)
            event = next(events, None)
            if event:
                event_time += event.time
        notes = [0] * 128
        for _, pitch in held:
            notes[pitch] = 1
        for pitch in onsets:
            notes[pitch] = 2
        yield notes


def _engine_frames(settings, variant: str, prompt: str, engine: str):
    # typeguard >=4.5 AST-parses jaxtyping string annotations ("*b t f") as Python
    # expressions on Python 3.13+, raising SyntaxError on upstream magenta_rt imports.
    try:
        import typeguard as _tg

        def _noop_typechecked(target=None, **_kwargs):
            return target if target is not None else (lambda fn: fn)

        _tg.typechecked = _noop_typechecked
    except ImportError:
        pass
    from magenta_rt import audio, paths
    from magenta_rt.config import MUSICCOCA, PIANOROLL_WITH_ONSETS

    checkpoint = model_file(paths.magenta_home(), variant, engine)
    if not checkpoint.is_file():
        raise ValueError(f"Missing local Magenta RealTime model: {checkpoint}. Provision assets with upstream mrt.")
    style_input = audio.Waveform.from_file(settings.style_audio) if settings.style_audio else prompt
    state = None
    if variant == "mrt3_base" and engine == "mlx":
        from magenta_rt import MagentaRTA2AMlxfn

        model = MagentaRTA2AMlxfn(size=variant)
        style = model.embed_style(style_input, use_mapper=not settings.style_audio)
        if settings.input_audio:
            import numpy as np
            from magenta_rt.mlx.spectrostream.encode import load_audio

            samples = load_audio(str(settings.input_audio))
            if not len(samples):
                raise ValueError("MRT3 needs a nonempty accompaniment input.")
            # Feed one extra silence frame to drain the encoder's 40 ms delay.
            frame_count = (len(samples) + FRAME_SAMPLES - 1) // FRAME_SAMPLES
            emitted = 0
            for index in range(frame_count + 1):
                chunk = samples[index * FRAME_SAMPLES:(index + 1) * FRAME_SAMPLES]
                padded = np.pad(chunk, ((0, FRAME_SAMPLES - len(chunk)), (0, 0)))
                track = audio.Waveform(padded, SAMPLE_RATE)
                output, state = model.generate(track, style=style, role=settings.role, state=state)
                valid = output.samples[:len(samples) - emitted]
                if len(valid):
                    yield audio.Waveform(valid, SAMPLE_RATE)
                    emitted += len(valid)
        else:
            for _ in range(settings.frames):
                output, state = model.generate(frames=1, style=style, role=settings.role, state=state)
                yield output
        return
    if settings.input_audio:
        raise ValueError("MRT3 waveform accompaniment requires the MLX engine.")
    if engine == "mlx":
        from magenta_rt import MagentaRTStdMlxfn

        model = MagentaRTStdMlxfn(size=variant)
    else:
        from magenta_rt import MagentaRTJax

        model = MagentaRTJax(size=variant)
    conditioning = {MUSICCOCA.key: model.embed_style(style_input, use_mapper=not settings.style_audio)}
    if variant == "mrt3_base":
        from magenta_rt.config import ROLE, ROLE_NAMES

        conditioning[ROLE.key] = [ROLE_NAMES.index(settings.role)]
    note_frames = _midi_frames(settings.midi_path, settings.frames) if settings.midi_path else [None] * settings.frames
    for notes in note_frames:
        if notes is not None:
            conditioning[PIANOROLL_WITH_ONSETS.key] = notes
        output, state = model.generate(conditioning=conditioning, frames=1, state=state)
        yield output


def main() -> None:
    import numpy as np
    from magenta_rt import paths

    request = json.load(sys.stdin)
    paths.set_magenta_home(request["checkpoints_dir"])
    frames = _engine_frames(
        SimpleNamespace(**request["settings"]), request["variant"], request["prompt"], request["engine"],
    )
    with wave.open(request["output"], "wb") as target:
        target.setparams((CHANNELS, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        for frame in frames:
            if frame.sample_rate != SAMPLE_RATE or frame.num_channels != CHANNELS:
                raise ValueError("Magenta RealTime produced audio outside the 48 kHz stereo contract.")
            pcm = (np.clip(frame.samples, -1.0, 32767 / 32768) * 32768).astype("<i2").tobytes()
            target.writeframesraw(pcm)


if __name__ == "__main__":
    main()
