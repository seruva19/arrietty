"""Checkpoint provisioning for MIDI-DDSP.

The release is the single archive upstream's `midi_ddsp_download_model_weights` fetches,
`midi_ddsp_model_weights_urmp_9_10.zip` on the repository's `models` branch (pinned here by commit). It holds two
TensorFlow `save_weights` checkpoints: the Synthesis Generator with DDSP Inference and the reverbs
(`synthesis_generator/50000`) and the Expression Generator (`expression_generator/5000`), each next to the `train.log`
upstream reads its hyperparameters from. Every archive member is checked against its pinned size and sha256, the
checkpoints are read without TensorFlow (the TensorBundle reader of the `ddsp_timbre` backend), mapped onto this
backend's PyTorch modules with every stored tensor accounted for, and saved as safetensors. The archive and the
extracted files are deleted afterwards. The checkpoints carry no optimizer state (`save_weights`), so a fine-tune starts
a fresh Adam, as upstream's `--restore_path` does.

Terms: the code is Apache-2.0 (magenta/midi-ddsp LICENSE). The weights archive sits in the same Apache-2.0 repository
with no licence file of its own; they were trained on URMP, whose dataset page and documentation ask for a citation and
state no licence.
"""

from __future__ import annotations

import ast
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

from arrietty.assets.ddsp_timbre import _check, _gru_reorder, contiguous_float32, read_bundle

CODE = ("magenta/midi-ddsp", "d7af42704a63b47267ae6a1bc0fee1ed7dc5c855")  # midi-ddsp 0.2.6
WEIGHTS_COMMIT = "d466030e5a7dce7e71917775ae3e7d5088e840e5"  # branch `models`
ARCHIVE = "midi_ddsp_model_weights_urmp_9_10.zip"
ARCHIVE_URL = f"https://github.com/magenta/midi-ddsp/raw/{WEIGHTS_COMMIT}/{ARCHIVE}"
ARCHIVE_PIN = (48_429_473, "46bae44c16c3399c24f8f0ba2557fc0432bc12aa23088606d465b22fec2cd05e")
PREFIX = "midi_ddsp_model_weights_urmp_9_10/"
MEMBERS: dict[str, tuple[int, str]] = {
    "synthesis_generator/50000.index": (13_643, "d1529b405eac9a9d365edb6451a946f8e943d2bcffbeda45da4ece9ea25506e4"),
    "synthesis_generator/50000.data-00000-of-00001": (50_081_597, "781cf09aebfb28c176b566c5290d953814759b7bc63f417df6bba0c2619991cd"),
    "synthesis_generator/train.log": (156_155, "4d7932e2b7824f8038592813539ab2ce30b5dde62ca776f198911f334ed0a8fd"),
    "expression_generator/5000.index": (2_159, "61c2e6aa8b70fe511d3d1613892addc3479165e0096c189f2c2eabf364f34375"),
    "expression_generator/5000.data-00000-of-00001": (2_169_184, "1ab440592186ffbd4b48e3b70395a7112d8a297f20bdc37fda35fa87ccd0c2e3"),
    "expression_generator/train.log": (10_750, "8b0c09320f620a765e6383d960f4f28054c1488b5ce8f85c5a40e4c361213e5d"),
}
VARIANTS = ("urmp",)
SYNTHESIS_FILE, EXPRESSION_FILE, HPARAMS_FILE = "synthesis_generator.safetensors", "expression_generator.safetensors", "hparams.json"
FILES = (SYNTHESIS_FILE, EXPRESSION_FILE, HPARAMS_FILE, "PROVENANCE.json")
V = "/.ATTRIBUTES/VARIABLE_VALUE"
SYNTHESIS_PARAMETERS = 12_508_933  # upstream's model.summary(): 12,505,093 trainable + 3,840 batch-norm statistics


def variant_dir(root: Path, variant: str) -> Path:
    return Path(root) / variant


def missing_midi_ddsp_checkpoints(root: Path, variant: str) -> list[str]:
    target = variant_dir(root, variant)
    return [name for name in FILES if not (target / name).is_file()]


class _Recorder(dict):
    """The checkpoint's tensors; remembers which were read so nothing is silently left out."""

    def __init__(self, tensors: dict):
        super().__init__(tensors)
        self.used: set[str] = set()

    def get(self, name):  # noqa: D401 - mapping helper
        key = name + V
        self.used.add(key)
        return self[key]

    def unused(self) -> list[str]:
        return sorted(set(self) - self.used)


def _dense(state, t, tf, pt):
    state[f"{pt}.weight"], state[f"{pt}.bias"] = t.get(f"{tf}/kernel").T, t.get(f"{tf}/bias")


def _layer_norm(state, t, tf, pt):
    state[f"{pt}.weight"], state[f"{pt}.bias"] = t.get(f"{tf}/gamma"), t.get(f"{tf}/beta")


def _normalize(state, t, tf, pt):
    state[f"{pt}.scale"], state[f"{pt}.shift"] = t.get(f"{tf}/scale").reshape(-1), t.get(f"{tf}/shift").reshape(-1)


def _embedding(state, t, tf, pt):
    state[f"{pt}.weight"] = t.get(f"{tf}/embeddings")


def _fc_stack_out(state, t, tf, pt, layers):
    for i in range(layers):
        _dense(state, t, f"{tf}/stack/layer_with_weights-{i}/layer_with_weights-0", f"{pt}.stack.{i}.dense")
        _layer_norm(state, t, f"{tf}/stack/layer_with_weights-{i}/layer_with_weights-1", f"{pt}.stack.{i}.norm")
    _dense(state, t, f"{tf}/dense_out", f"{pt}.dense_out")


def _gru(state, t, tf, pt):
    import numpy as np

    bias = t.get(f"{tf}/cell/bias")
    state[f"{pt}.gru.weight_ih_l0"] = _gru_reorder(t.get(f"{tf}/cell/kernel"), axis=1).T
    state[f"{pt}.gru.weight_hh_l0"] = _gru_reorder(t.get(f"{tf}/cell/recurrent_kernel"), axis=1).T
    state[f"{pt}.gru.bias_ih_l0"] = _gru_reorder(np.asarray(bias[0]), axis=0)
    state[f"{pt}.gru.bias_hh_l0"] = _gru_reorder(np.asarray(bias[1]), axis=0)


def _lstm(state, t, tf, pt):
    import numpy as np

    bias = t.get(f"{tf}/cell/bias")
    state[f"{pt}.lstm.weight_ih_l0"] = t.get(f"{tf}/cell/kernel").T  # Keras (i, f, c, o) is PyTorch's (i, f, g, o)
    state[f"{pt}.lstm.weight_hh_l0"] = t.get(f"{tf}/cell/recurrent_kernel").T
    state[f"{pt}.lstm.bias_ih_l0"] = bias
    state[f"{pt}.lstm.bias_hh_l0"] = np.zeros_like(bias)


def _bidirectional(state, t, tf, pt, cell):
    cell(state, t, f"{tf}/forward_layer", f"{pt}.forward_layer")
    cell(state, t, f"{tf}/backward_layer", f"{pt}.backward_layer")


def _conv1d_from_2d(state, t, tf, pt):
    state[f"{pt}.weight"] = t.get(f"{tf}/kernel")[:, 0].transpose(2, 1, 0)  # [k, 1, in, out] -> [out, in, k]
    state[f"{pt}.bias"] = t.get(f"{tf}/bias")


def convert_synthesis_generator(tensors: dict) -> dict:
    t, s = _Recorder(tensors), {}
    enc = "synth_coder/encoder"
    for block in range(1, 5):
        for n in (1, 2):
            base = f"{enc}/cnn/conv_block{block}"
            s[f"synth_coder.encoder.cnn.conv_block{block}.conv{n}.weight"] = t.get(f"{base}/conv{n}/kernel").transpose(3, 2, 0, 1)
            for tf_name, pt_name in (("gamma", "weight"), ("beta", "bias"), ("moving_mean", "running_mean"), ("moving_variance", "running_var")):
                s[f"synth_coder.encoder.cnn.conv_block{block}.bn{n}.{pt_name}"] = t.get(f"{base}/bn{n}/{tf_name}")
    _dense(s, t, f"{enc}/z_fc", "synth_coder.encoder.z_fc")
    _dense(s, t, f"{enc}/f0_ld_fc", "synth_coder.encoder.f0_ld_fc")
    _embedding(s, t, f"{enc}/instrument_emb", "synth_coder.encoder.instrument_emb")
    _bidirectional(s, t, f"{enc}/rnn", "synth_coder.encoder.rnn", _lstm)
    for head in ("harmonic_amp_fc", "harmonic_distribution_fc", "noise_mag_fc"):
        _dense(s, t, f"synth_coder/decoder/{head}", f"synth_coder.decoder.{head}")
    _fc_stack_out(s, t, "midi_decoder/z_preconditioning_stack", "midi_decoder.z_preconditioning_stack", 5)
    _embedding(s, t, "midi_decoder/instrument_emb", "midi_decoder.instrument_emb")
    dec = "midi_decoder/decoder"
    _dense(s, t, f"{dec}/q_pitch_emb", "midi_decoder.decoder.q_pitch_emb")
    f0 = f"{dec}/midi_to_f0"
    _bidirectional(s, t, f"{f0}/birnn", "midi_decoder.decoder.midi_to_f0.birnn", _gru)
    _gru(s, t, f"{f0}/rnn1", "midi_decoder.decoder.midi_to_f0.rnn1")
    _gru(s, t, f"{f0}/rnn2", "midi_decoder.decoder.midi_to_f0.rnn2")
    _normalize(s, t, f"{f0}/norm", "midi_decoder.decoder.midi_to_f0.norm")
    _dense(s, t, f"{f0}/dense_out", "midi_decoder.decoder.midi_to_f0.dense_out")
    harm = f"{dec}/midi_f0_to_harmonic"
    _conv1d_from_2d(s, t, f"{harm}/net/conv_in", "midi_decoder.decoder.midi_f0_to_harmonic.net.conv_in")
    for i in range(20):
        _conv1d_from_2d(s, t, f"{harm}/net/layers/{i}/layer_with_weights-0", f"midi_decoder.decoder.midi_f0_to_harmonic.net.layers.{i}")
        _normalize(s, t, f"{harm}/net/norms/{i}", f"midi_decoder.decoder.midi_f0_to_harmonic.net.norms.{i}")
    _normalize(s, t, f"{harm}/norm", "midi_decoder.decoder.midi_f0_to_harmonic.norm")
    _dense(s, t, f"{harm}/dense_out", "midi_decoder.decoder.midi_f0_to_harmonic.dense_out")
    _embedding(s, t, "reverb_module/magnitudes_embedding", "reverb_module.magnitudes_embedding")
    if t.unused():
        raise ValueError(f"Synthesis Generator checkpoint entries left unmapped: {t.unused()[:5]}")
    return s


def convert_expression_generator(tensors: dict) -> dict:
    t, s = _Recorder(tensors), {}
    _bidirectional(s, t, "birnn", "birnn", _gru)
    _fc_stack_out(s, t, "dense_out/dense_out", "dense_out.dense_out", 2)
    _dense(s, t, "duration_emb", "duration_emb")
    _embedding(s, t, "instrument_emb", "instrument_emb")
    _embedding(s, t, "pitch_emb", "pitch_emb")
    _normalize(s, t, "norm", "norm")
    _gru(s, t, "rnn1", "rnn1")
    _gru(s, t, "rnn2", "rnn2")
    if t.unused():
        raise ValueError(f"Expression Generator checkpoint entries left unmapped: {t.unused()[:5]}")
    return s


def read_hparams(train_log: str) -> dict:
    """`training_utils.get_hp`: the first logged hyperparameter dict (the line's text after its 32-character prefix)."""
    for line in train_log.splitlines():
        if "{'add_synth_loss':" in line:
            return ast.literal_eval(line.strip()[32:])
    raise ValueError("No hyperparameter line in the MIDI-DDSP train.log")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_archive(archive: Path, staging: Path) -> dict[str, str]:
    """Extract the pinned members (sizes and digests checked) into `staging`; returns {member: sha256}."""
    digests = {}
    with zipfile.ZipFile(archive) as bundle:
        for name, (size, sha) in MEMBERS.items():
            data = bundle.read(PREFIX + name)
            if len(data) != size or _sha256_bytes(data) != sha:
                raise RuntimeError(f"{ARCHIVE}:{name} is {len(data)} bytes with sha256 {_sha256_bytes(data)}; the pin is {size} and {sha}")
            path = staging / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            digests[name] = sha
    return digests


def convert_release(staging: Path) -> tuple[dict, dict, dict]:
    """(synthesis generator state, expression generator state, hparams) from an extracted release."""
    synthesis = convert_synthesis_generator(read_bundle(staging / "synthesis_generator/50000.index",
                                                        staging / "synthesis_generator/50000.data-00000-of-00001"))
    expression = convert_expression_generator(read_bundle(staging / "expression_generator/5000.index",
                                                          staging / "expression_generator/5000.data-00000-of-00001"))
    return synthesis, expression, read_hparams((staging / "synthesis_generator/train.log").read_text(encoding="utf-8"))


def download_midi_ddsp_checkpoints(root: Path, variant: str) -> dict[str, str]:
    import numpy as np
    from safetensors.numpy import save_file

    if variant not in VARIANTS:
        raise ValueError(f"Unknown MIDI-DDSP variant: {variant}")
    target = variant_dir(root, variant)
    staging = target / "staging"
    staging.mkdir(parents=True, exist_ok=True)
    archive = staging / ARCHIVE
    if not archive.is_file():
        partial = archive.with_suffix(".part")
        with urllib.request.urlopen(ARCHIVE_URL, timeout=60) as response, partial.open("wb") as handle:  # noqa: S310 - pinned https URL
            while block := response.read(1 << 20):
                handle.write(block)
        partial.replace(archive)
    _check(archive, ARCHIVE_PIN[0], ARCHIVE_PIN[1], ARCHIVE_URL)
    digests = extract_archive(archive, staging)
    synthesis, expression, hparams = convert_release(staging)
    # PyTorch's LSTM adds a second (zero) bias per direction that Keras does not have: 2 x 4 x 256 values.
    parameters = int(sum(np.prod(v.shape) for k, v in synthesis.items() if not k.endswith("lstm.bias_hh_l0")))
    if parameters != SYNTHESIS_PARAMETERS:
        raise RuntimeError(f"Synthesis Generator holds {parameters} values; upstream's summary reports {SYNTHESIS_PARAMETERS}")
    source = f"{ARCHIVE_URL} (sha256 {ARCHIVE_PIN[1]})"
    save_file(contiguous_float32(synthesis), str(target / SYNTHESIS_FILE), metadata={"source": source, "step": "50000"})
    save_file(contiguous_float32(expression), str(target / EXPRESSION_FILE), metadata={"source": source, "step": "5000"})
    (target / HPARAMS_FILE).write_text(json.dumps(hparams, indent=2, sort_keys=True), encoding="utf-8")
    converted = {name: {"size": (target / name).stat().st_size,
                        "sha256": hashlib.sha256((target / name).read_bytes()).hexdigest()}
                 for name in (SYNTHESIS_FILE, EXPRESSION_FILE, HPARAMS_FILE)}
    provenance = {
        "variant": variant, "archive": {"url": ARCHIVE_URL, "size": ARCHIVE_PIN[0], "sha256": ARCHIVE_PIN[1]},
        "members": {n: {"size": MEMBERS[n][0], "sha256": d} for n, d in digests.items()},
        "code": {"repo": CODE[0], "commit": CODE[1]}, "synthesis_generator_values": parameters,
        "expression_generator_values": int(sum(np.prod(v.shape) for v in expression.values())),
        "converted_files": converted,
        "read_without_tensorflow": True, "optimizer_state": "none (upstream save_weights)",
        "terms": "Apache-2.0 code (magenta/midi-ddsp); the weights archive has no licence file of its own; trained on URMP (no licence stated)",
    }
    (target / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    for path in sorted(staging.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        path.unlink() if path.is_file() else path.rmdir()
    staging.rmdir()
    return {"variant_dir": str(target), "parameters": str(parameters)}
