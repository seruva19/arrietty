"""Optional upstream inference on explicitly provisioned assets."""
from __future__ import annotations

import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from arrietty.config import ConfigError
from arrietty.training.audio_midi import _input, _read_audio
from arrietty.training.model_optimization import optimize_loaded_model

CLAMP_WEIGHTS = (
    "weights_clamp3_saas_h_size_768_t_model_FacebookAI_xlm-roberta-base_t_length_128_"
    "a_size_768_a_layers_12_a_length_128_s_size_768_s_layers_12_p_size_64_p_length_512.pth"
)


def _directory(path, label):
    if path is None or not path.is_dir():
        raise ConfigError(f"Provide a local {label} directory.")
    return path.resolve()


def _checkpoint(config):
    return config.audio_midi.native_checkpoint or config.trainer.checkpoints_dir


def _transformer(config):
    from transformers import AutoModel

    directory = _directory(_checkpoint(config), "model snapshot")
    return AutoModel.from_pretrained(
        str(directory), trust_remote_code=True, local_files_only=True,
    ).to(config.trainer.device).eval()


def _install_jax_t5x_compat() -> None:
    try:
        import jax
        import jax.experimental.pjit as _pjit
    except Exception:
        return
    if not hasattr(_pjit, "PartitionSpec") and hasattr(jax, "sharding") and hasattr(jax.sharding, "PartitionSpec"):
        _pjit.PartitionSpec = jax.sharding.PartitionSpec
    if not hasattr(_pjit, "with_sharding_constraint") and hasattr(jax, "lax") and hasattr(jax.lax, "with_sharding_constraint"):
        _pjit.with_sharding_constraint = jax.lax.with_sharding_constraint
    if not hasattr(_pjit, "pjit") and hasattr(jax, "jit"):
        _pjit.pjit = jax.jit
    try:
        import jax.core as _jcore
        import jax.extend.core as _jecore

        if hasattr(_jecore, "get_opaque_trace_state"):
            _jcore.get_opaque_trace_state = _jecore.get_opaque_trace_state
    except Exception:
        pass


def _mt3(config, source, output):
    import gin
    import librosa

    _install_jax_t5x_compat()

    import sys

    root = _directory(config.audio_midi.upstream_source, "MT3 checkout")
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    checkpoint = _directory(_checkpoint(config), "multitrack MT3 checkpoint")
    notebook = _input(root / "mt3/colab/music_transcription_with_transformers.ipynb", "MT3 notebook")
    nb = json.loads(notebook.read_text(encoding="utf-8"))
    definitions = next(("".join(cell["source"]) for cell in nb["cells"]
                        if cell["cell_type"] == "code" and "class InferenceModel" in "".join(cell["source"])), None)
    if definitions is None:
        raise ConfigError("The MT3 checkout does not contain the supported inference notebook.")
    gin_dir = root / "mt3" / "gin" if (root / "mt3" / "gin").is_dir() else root / "gin"
    tree = ast.parse(definitions.replace("/content/mt3/gin/", gin_dir.as_posix() + "/"))
    # Load the upstream T5X wrapper without notebook UI, installation, or telemetry cells.
    tree.body = [node for node in tree.body if
                 (isinstance(node, ast.Import) and all(alias.name != "nest_asyncio" for alias in node.names))
                 or (isinstance(node, ast.ImportFrom) and node.module != "google.colab")
                 or (isinstance(node, ast.ClassDef) and node.name == "InferenceModel")]
    namespace = {"SAMPLE_RATE": 16000, "__name__": __name__}
    with gin.unlock_config():
        gin.clear_config()
        try:
            exec(compile(tree, str(notebook), "exec"), namespace)
            model = namespace["InferenceModel"](str(checkpoint), "mt3")
            samples, _ = librosa.load(source, sr=16000, mono=True)
            notes = model(samples)
            namespace["note_seq"].sequence_proto_to_midi_file(notes, str(output))
        finally:
            gin.clear_config()


def _resolve_yourmt3_python() -> list[str]:
    """Return an isolated Python command for GPL-3.0 YourMT3+ execution."""
    host_py = Path(sys.executable).resolve()
    explicit = os.environ.get("ARRIETTY_YOURMT3_PYTHON", "").strip()
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise ConfigError(f"ARRIETTY_YOURMT3_PYTHON does not exist: {path}")
        if not path.name.lower().startswith("python"):
            raise ConfigError(f"ARRIETTY_YOURMT3_PYTHON must point to a Python interpreter, got: {path.name}")
        if path == host_py:
            raise ConfigError(
                "ARRIETTY_YOURMT3_PYTHON must point to a dedicated isolated venv interpreter, "
                "not the core Arrietty interpreter."
            )
        return [str(path)]
    repo_root = Path(__file__).resolve().parents[3]
    for candidate in (
        repo_root / ".venv-yourmt3-plus" / "Scripts" / "python.exe",
        repo_root / ".venv-yourmt3-plus" / "bin" / "python",
    ):
        if candidate.is_file():
            resolved = candidate.resolve()
            if resolved != host_py:
                return [str(resolved)]
    raise ConfigError(
        "YourMT3+ upstream code is GPL-3.0 and must run in an isolated uv environment. "
        "Provision it with scripts/bootstrap_backend_env.py --backend yourmt3_plus or set ARRIETTY_YOURMT3_PYTHON."
    )


def _yourmt3_worker_device_and_env(device: str) -> tuple[str, dict[str, str]]:
    """Build sanitized isolated subprocess env and remapped CUDA device string."""
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONUSERBASE"}
    }
    env.update({
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONHASHSEED": "0",
        "PYTHONNOUSERSITE": "1",
    })
    worker_device = device
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    elif device.startswith("cuda:"):
        env["CUDA_VISIBLE_DEVICES"] = device.split(":", 1)[1]
        worker_device = "cuda:0"
    return worker_device, env


def _yourmt3_plus(config, source, output):
    """Run YourMT3+ strictly inside an isolated GPL-3.0 subprocess (never importing GPL code in-process)."""
    root = _directory(config.audio_midi.upstream_source, "YourMT3+ checkout")
    checkpoint = _checkpoint(config)
    if checkpoint is None or not Path(checkpoint).exists():
        raise ConfigError("Provision the local Apache-2.0 YourMT3+ checkpoint snapshot first.")
    quant_mode = str(getattr(config.trainer, "quantization_mode", "none") or "none")
    if quant_mode != "none" and bool(getattr(config.trainer, "quantization_fail_if_unsupported", True)):
        raise ConfigError(
            f"YourMT3+ runs in an isolated GPL-3.0 subprocess and does not support quantization_mode={quant_mode!r}."
        )
    py_cmd = _resolve_yourmt3_python()
    worker = (
        "import pathlib, shutil, sys, torch\n"
        "repo, ckpt, src, out, dev = sys.argv[1:6]\n"
        "repo_p = pathlib.Path(repo)\n"
        "sys.path.insert(0, str(repo_p / 'amt' / 'src'))\n"
        "sys.path.insert(0, str(repo_p))\n"
        "_orig_load = torch.load\n"
        "def _compat_load(*a, **kw):\n"
        "    kw.setdefault('weights_only', False)\n"
        "    return _orig_load(*a, **kw)\n"
        "torch.load = _compat_load\n"
        "from model_helper import load_model_checkpoint, transcribe as ymt3_transcribe\n"
        "exp_id = 'mc13_256_all_cross_v6_xk5_amp0811_edr005_attend_c_full_plus_2psn_nl26_sb_b26r_800k'\n"
        "ckpt_p = pathlib.Path(ckpt)\n"
        "src_ckpt = ckpt_p if ckpt_p.is_file() else next(ckpt_p.rglob('*.ckpt'), None)\n"
        "if src_ckpt is not None:\n"
        "    for base in (repo_p / 'amt' / 'logs', repo_p / 'logs'):\n"
        "        dst = base / '2024' / exp_id / 'checkpoints' / 'model.ckpt'\n"
        "        dst.parent.mkdir(parents=True, exist_ok=True)\n"
        "        if not dst.is_file() or dst.stat().st_size != src_ckpt.stat().st_size:\n"
        "            shutil.copyfile(src_ckpt, dst)\n"
        "ymt3_args = [\n"
        "    f'{exp_id}@model.ckpt', '-p', '2024', '-tk', 'mc13_full_plus_256',\n"
        "    '-dec', 'multi-t5', '-nl', '26', '-enc', 'perceiver-tf',\n"
        "    '-ac', 'spec', '-hop', '300', '-atc', '1', '-pr', '16' if dev.startswith('cuda') else '32',\n"
        "]\n"
        "model = load_model_checkpoint(args=ymt3_args, device='cpu').to(dev)\n"
        "stem = pathlib.Path(src).stem\n"
        "mid_path = ymt3_transcribe(model, {'filepath': src, 'track_name': stem, 'path': src, 'name': stem})\n"
        "pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)\n"
        "shutil.copyfile(mid_path, out)\n"
    )
    worker_device, env = _yourmt3_worker_device_and_env(str(config.trainer.device))
    result = subprocess.run(
        [*py_cmd, "-s", "-c", worker, str(root), str(Path(checkpoint).resolve()),
         str(Path(source).resolve()), str(Path(output).resolve()), worker_device],
        cwd=root, env=env, capture_output=True, text=True, timeout=900,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()[-800:]
        raise ConfigError(f"YourMT3+ isolated worker failed (rc={result.returncode}): {detail}")
    _input(output, "YourMT3+ output MIDI")


def transcribe(config, source, output):
    backend = config.trainer.backend
    if backend == "mt3":
        _mt3(config, source, output)
    elif backend == "yourmt3_plus":
        _yourmt3_plus(config, source, output)
    elif backend == "muscriptor":
        from muscriptor.main import app

        checkpoint = _input(_checkpoint(config), "MuScriptor safetensors checkpoint")
        app(args=["transcribe", str(source), "--output", str(output), "--format", "midi",
                  "--model", str(checkpoint), "--device", config.trainer.device, "--detect-tempo", "false"],
            standalone_mode=False)
    else:
        import torch

        model = _transformer(config)
        if getattr(config.trainer, "quantization_mode", "none") != "none":
            model.requires_grad_(False)
        with optimize_loaded_model(model, config, device=torch.device(config.trainer.device), mode="infer"), torch.inference_mode():
            result = model.transcribe(str(source))
        output.write_bytes(result["midi"])
        return {"abc": result["abc"], "events": result["events"]}
    return {}


def _clamp(config, modalities, run_dir):
    settings = config.audio_midi
    root = _directory(settings.upstream_source, "CLaMP 3 checkout")
    _input(root / "clamp3_embd.py", "CLaMP 3 extraction script")
    weights = _input(settings.native_checkpoint or root / "code" / CLAMP_WEIGHTS, "CLaMP 3 weights")
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONHASHSEED": "0"}
    device = config.trainer.device
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    elif device.startswith("cuda:"):
        env["CUDA_VISIBLE_DEVICES"] = device.split(":", 1)[1]
    result = {}
    with tempfile.TemporaryDirectory(dir=run_dir) as scratch:
        scratch = Path(scratch)
        checkout = scratch / "clamp3"
        shutil.copytree(root, checkout, ignore=shutil.ignore_patterns(
            ".git", ".venv", "__pycache__", "temp", "cache", "*.pth", "*.pt", "*.safetensors",
        ))
        (checkout / "code" / CLAMP_WEIGHTS).symlink_to(weights.resolve())
        # Under transformers 5.x, HubertEncoder(StableLayerNorm).forward no longer populates
        # BaseModelOutput.hidden_states when invoked directly by CLaMP 3's MusicHubertModel.
        compat_dir = scratch / "_clamp3_compat"
        compat_dir.mkdir()
        (compat_dir / "sitecustomize.py").write_text(
            "try:\n"
            "    from transformers.models.hubert import modeling_hubert as _mh\n"
            "    from transformers.modeling_outputs import BaseModelOutput as _BMO\n"
            "    for _cls_name in ('HubertEncoder', 'HubertEncoderStableLayerNorm'):\n"
            "        _cls = getattr(_mh, _cls_name, None)\n"
            "        if _cls is None or getattr(_cls.forward, '_arrietty_hs_compat', False):\n"
            "            continue\n"
            "        _orig = _cls.forward\n"
            "        def _make_fwd(_fn):\n"
            "            def _fwd(self, hidden_states, *args, **kwargs):\n"
            "                want = kwargs.get('output_hidden_states') or getattr(self.config, 'output_hidden_states', False)\n"
            "                if not want:\n"
            "                    return _fn(self, hidden_states, *args, **kwargs)\n"
            "                collected = []\n"
            "                handles = []\n"
            "                def _pre(_m, inp):\n"
            "                    if not collected:\n"
            "                        collected.append(inp[0])\n"
            "                def _post(_m, _inp, out):\n"
            "                    collected.append(out[0] if isinstance(out, tuple) else out)\n"
            "                layers = getattr(self, 'layers', ())\n"
            "                if len(layers):\n"
            "                    handles.append(layers[0].register_forward_pre_hook(_pre))\n"
            "                    for _l in layers:\n"
            "                        handles.append(_l.register_forward_hook(_post))\n"
            "                try:\n"
            "                    res = _fn(self, hidden_states, *args, **kwargs)\n"
            "                finally:\n"
            "                    for _h in handles:\n"
            "                        _h.remove()\n"
            "                if isinstance(res, _BMO) and res.hidden_states is None and collected:\n"
            "                    if hasattr(self, 'layer_norm') and len(collected) > 1:\n"
            "                        collected[-1] = res.last_hidden_state\n"
            "                    res = _BMO(last_hidden_state=res.last_hidden_state, hidden_states=tuple(collected), attentions=res.attentions)\n"
            "                return res\n"
            "            _fwd._arrietty_hs_compat = True\n"
            "            return _fwd\n"
            "        _cls.forward = _make_fwd(_orig)\n"
            "except Exception:\n"
            "    pass\n",
            encoding="utf-8",
        )
        prev_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{compat_dir}{os.pathsep}{prev_pp}" if prev_pp else str(compat_dir)
        for modality in modalities:
            source = scratch / modality
            source.mkdir()
            if modality == "text":
                (source / "input.txt").write_text(settings.prompt, encoding="utf-8")
            else:
                path = settings.midi_path if modality == "midi" else settings.source_audio
                shutil.copyfile(path, source / ("input" + path.suffix.lower()))
            target = scratch / (modality + "-embedding")
            subprocess.run([sys.executable, str(checkout / "clamp3_embd.py"), str(source), str(target),
                            "--get_global"], cwd=checkout, env=env, check=True)
            result[modality] = np.load(_input(target / "input.npy", "CLaMP 3 embedding"), allow_pickle=False).reshape(-1)
    return result


def embeddings(config, modalities, run_dir):
    import torch

    from arrietty.training.music_analysis import _unit

    backend, variant = config.trainer.backend, config.trainer.model_variant
    if backend == "clamp3":
        values = _clamp(config, modalities, run_dir)
    else:
        from torchaudio.functional import resample

        source = config.audio_midi.source_audio
        samples, rate = _read_audio(source)
        wav = resample(torch.from_numpy(samples.mean(axis=1)), rate, 24000)
        if backend == "mert_v2":
            from transformers import AutoFeatureExtractor

            model = _transformer(config)
            processor = AutoFeatureExtractor.from_pretrained(
                str(_checkpoint(config)), trust_remote_code=True, local_files_only=True,
            )
        else:
            from muq import MuQ, MuQMuLan
            from arrietty.transformers_compat import install_wav2vec2_conformer_compat

            install_wav2vec2_conformer_compat()

            joint = variant == "muq_mulan_large"
            cls = MuQMuLan if joint else MuQ
            root = _directory(_checkpoint(config), "MuQ snapshot")
            model = cls.from_pretrained(str(root), local_files_only=True).to(config.trainer.device).eval()
        if getattr(config.trainer, "quantization_mode", "none") != "none":
            model.requires_grad_(False)
        with optimize_loaded_model(model, config, device=torch.device(config.trainer.device), mode="infer"), torch.inference_mode():
            if backend == "mert_v2":
                batch = processor(wav.numpy(), sampling_rate=24000, return_tensors="pt").to(config.trainer.device)
                output = model(**batch, output_hidden_states=False)
                feat_mask = getattr(output, "feature_attention_mask", None)
                if feat_mask is not None:
                    mask = feat_mask[..., None]
                    audio = (output.last_hidden_state * mask).sum(1) / mask.sum(1).clamp_min(1)
                else:
                    audio = output.last_hidden_state.mean(1)
            else:
                wavs = wav.unsqueeze(0).to(config.trainer.device)
                audio = model(wavs=wavs) if joint else model(wavs, output_hidden_states=False).last_hidden_state.mean(1)
            values = {"audio": audio.float().cpu().numpy().reshape(-1)}
            if "text" in modalities:
                values["text"] = model(texts=[config.audio_midi.prompt]).float().cpu().numpy().reshape(-1)
    if any(not vector.size or not np.isfinite(vector).all() for vector in values.values()):
        raise ConfigError("Native encoder returned an invalid embedding.")
    return {key: _unit(vector) for key, vector in values.items()}

