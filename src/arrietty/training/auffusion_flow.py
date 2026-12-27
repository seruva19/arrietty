"""Flow matching on Auffusion's host waveform projection over a frozen render."""

from dataclasses import replace

from arrietty.config_base import ConfigError
from arrietty.training import encoder_cache, music_flow


def _projection():
    import torch
    from arrietty.training.foley_svc import FEATURES

    model = torch.nn.Sequential(torch.nn.Linear(FEATURES, FEATURES, bias=False))
    torch.nn.init.eye_(model[0].weight)
    return model.requires_grad_(False)


def _velocity(model, features, state):
    import torch

    x = torch.cat((features[..., :-1], state[..., None]), dim=-1)
    return model(x)[..., -1] - state


def train(config, run_dir, log_event, update_metrics):
    import torch
    from arrietty.training.open_generation import _audio_pair, _read_audio, _render, _render_cache, _training_pairs

    if config.audio_diffusion.midi_repa_weight or config.audio_diffusion.self_flow_weight:
        raise ConfigError("Auffusion does not supply MIDI-REPA targets or Self-Flow predictions")
    model = _projection()
    adapter = music_flow.inject_native(config, model, ["0"])
    adapter.metadata["engine"] = config.audio_midi.engine
    flow = music_flow.FlowTraining(config, model, config.audio_diffusion)
    optimizer = music_flow.optimizer(model, config)
    pairs = music_flow.pairs_for(config)
    examples = []
    cache = None
    if encoder_cache.enabled(config):
        cache = _render_cache(config, config.dataset.manifest_csv, run_dir, log_event, pairs)
        size = 1 if pairs else config.trainer.batch_size
        examples = [(range(i, min(i + size, len(cache.items))), [pairs[i].weight] if pairs else None)
                    for i in range(0, len(cache.items), size)]
    elif pairs:
        for pair in pairs:
            settings = replace(config.audio_midi, prompt=pair.prompt)
            base = _render(replace(config, audio_midi=settings), run_dir)
            examples.append(([_audio_pair(base, _read_audio(path)) for path in
                              (pair.chosen_audio, pair.rejected_audio)], [pair.weight]))
    else:
        rows = list(_training_pairs(config, config.dataset.manifest_csv, run_dir))
        size = config.trainer.batch_size
        examples = [(rows[i:i + size], None) for i in range(0, len(rows), size)]
    if not examples:
        raise ConfigError("Auffusion requires at least one training example")
    step = 0
    for epoch in range(config.trainer.epochs):
        for rows, weights in examples:
            if cache:
                rows = [pair for i in rows for pair in cache.get(i, epoch)[2]]
            lengths = torch.tensor([len(y) for _, y in rows])
            features, target = (torch.nn.utils.rnn.pad_sequence(
                [torch.as_tensor(x, dtype=torch.float32) for x in group], batch_first=True
            ) for group in zip(*rows, strict=True))
            mask = torch.arange(target.size(1))[None, :] < lengths[:, None]
            time, _ = flow.draw(target)
            initial = features[..., -1]
            state = torch.lerp(initial, target, time[:, None])
            optimizer.zero_grad()
            loss = flow.loss(lambda: _velocity(model, features, state), target - initial, time, weights=weights, mask=mask)
            loss.backward()
            optimizer.step()
            step += 1
            update_metrics(step, config.trainer.epochs * len(examples), {**flow.step(), "loss": float(loss.detach())})
    if cache:
        cache.finish()
    flow.finalize()
    path = adapter.save(model, run_dir / "final_adapter")
    log_event("info", "complete", "Saved Auffusion waveform flow adapter.", {"adapter": str(path)})


def project(config, audio):
    import torch
    from arrietty.training.foley_svc import _features

    model = _projection()
    path = config.eval.adapter_path
    if path and not music_flow.load_native(model, path, "auffusion", config.trainer.model_variant):
        raise ConfigError("Expected an Auffusion waveform flow adapter")
    steps = config.audio_diffusion.inference_steps
    if steps < 1:
        raise ConfigError("Auffusion requires positive integration steps")
    with torch.no_grad(), music_flow.stack(model.eval(), config):
        features = torch.tensor(_features(audio).copy(), dtype=torch.float32)
        state = features[..., -1]
        for _ in range(steps):
            state = state + _velocity(model, features, state) / steps
        return state.numpy().T
