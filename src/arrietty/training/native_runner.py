#!/usr/bin/env python3
"""Built-in native runner for upstream Foley, SVC, and open-generation backends.

Implements Arrietty's ``native_runner`` CLI contract used by
``arrietty.training.foley_svc`` and ``arrietty.training.open_generation``:

    python -m arrietty.training.native_runner \\
        --backend <id> --variant <variant> --checkpoint <path> \\
        --prompt <text> --seed <int> --device <device> --output <out.wav|out.mid> \\
        [--input <video|audio|midi>] [--lyrics <lyrics>] [--upstream-source <dir>]
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


def default_native_runner_path() -> Path:
    """Return the path to this built-in native runner script."""
    return Path(__file__).resolve()


def _find_upstream(
    name: str,
    *,
    upstream_source: str | Path | None = None,
    checkpoint: str | Path | None = None,
) -> Path:
    """Locate an upstream source checkout using explicit, env, or relative paths."""
    candidates: list[Path] = []
    if upstream_source:
        src = Path(upstream_source).expanduser()
        candidates.append(src)
        candidates.append(src / name)

    env_root = os.environ.get("ARRIETTY_UPSTREAM_ROOT", "").strip()
    if env_root:
        candidates.append(Path(env_root).expanduser() / name)

    ckpt_resolved: Path | None = None
    if checkpoint:
        ckpt_resolved = Path(checkpoint).expanduser().resolve()
        base = ckpt_resolved if ckpt_resolved.is_dir() else ckpt_resolved.parent
        candidates.extend(
            [
                base / name,
                base.parent / "_upstream" / name,
                base.parent.parent / "_upstream" / name,
                base.parent.parent.parent / "_upstream" / name,
                base.parent / name,
            ]
        )

    repo_root = Path(__file__).resolve().parents[3]
    candidates.append(repo_root / "vendor" / name)

    seen: set[Path] = set()
    unique: list[Path] = []
    for cand in candidates:
        if cand not in seen:
            seen.add(cand)
            unique.append(cand)
            if cand.is_dir():
                if not upstream_source and ckpt_resolved is not None and cand.resolve() == ckpt_resolved:
                    continue
                return cand
    raise FileNotFoundError(
        f"Upstream checkout '{name}' not found. Set audio_midi.upstream_source or "
        f"ARRIETTY_UPSTREAM_ROOT. Searched: {[str(p) for p in unique]}"
    )


def _run_subprocess(cmd: list[str], *, cwd: Path, env: dict[str, str]) -> None:
    result = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True)
    if result.returncode != 0:
        err_tail = (result.stderr or result.stdout or "").strip()[-1500:]
        sys.stderr.write(f"Upstream rc={result.returncode}\n{err_tail}\n")
        raise RuntimeError(f"Upstream rc={result.returncode}: {err_tail[-700:]}")


def _copy_audio_as_wav(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix.lower() == ".wav":
        shutil.copyfile(src, dst)
        return
    try:
        data, sr = sf.read(str(src))
        sf.write(str(dst), data, sr)
    except Exception:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(src), str(dst)], check=True)


def _install_xformers_sdpa_shim() -> None:
    """Provide a PyTorch SDPA drop-in when ``xformers`` is unavailable."""
    import importlib.machinery
    import importlib.util
    import torch
    import torch.nn.functional as F

    existing = sys.modules.get("xformers")
    if existing is not None and hasattr(existing, "ops"):
        return
    if importlib.util.find_spec("xformers") is not None:
        return

    class LowerTriangularMask:
        pass

    def memory_efficient_attention(q, k, v, attn_bias=None, p: float = 0.0, scale=None):
        # xFormers uses (B, T, H, D); PyTorch SDPA uses (B, H, T, D).
        qt = q.transpose(1, 2)
        kt = k.transpose(1, 2)
        vt = v.transpose(1, 2)
        is_causal = isinstance(attn_bias, LowerTriangularMask)
        mask = None if is_causal else attn_bias
        out = F.scaled_dot_product_attention(
            qt,
            kt,
            vt,
            attn_mask=mask,
            dropout_p=float(p) if p else 0.0,
            is_causal=is_causal,
            scale=scale,
        )
        return out.transpose(1, 2)

    ops_mod = types.ModuleType("xformers.ops")
    ops_mod.__spec__ = importlib.machinery.ModuleSpec("xformers.ops", loader=None)
    ops_mod.LowerTriangularMask = LowerTriangularMask
    ops_mod.memory_efficient_attention = memory_efficient_attention
    ops_mod.unbind = torch.unbind

    xf_mod = types.ModuleType("xformers")
    xf_mod.__spec__ = importlib.machinery.ModuleSpec("xformers", loader=None, is_package=True)
    xf_mod.__path__ = []
    xf_mod.ops = ops_mod
    sys.modules["xformers"] = xf_mod
    sys.modules["xformers.ops"] = ops_mod


def _pythonpath_with(*entries: Path) -> str:
    prefix = os.pathsep.join(str(p) for p in entries)
    existing = os.environ.get("PYTHONPATH", "")
    return f"{prefix}{os.pathsep}{existing}" if existing else prefix


def run_auffusion(args: argparse.Namespace) -> None:
    import diffusers.utils as _du
    from diffusers.utils.torch_utils import randn_tensor as _randn_tensor

    if not hasattr(_du, "randn_tensor"):
        _du.randn_tensor = _randn_tensor
    import torch

    repo = _find_upstream("Auffusion", upstream_source=args.upstream_source, checkpoint=args.checkpoint)
    sys.path.insert(0, str(repo))
    from auffusion_pipeline import AuffusionPipeline

    # Diffusers >= 0.43 strict components/to() rejects list attributes and vocoder without .dtype.
    def _auffusion_to(self, torch_device=None, torch_dtype=None, *a, **kw):
        for attr in ("vae", "unet", "vocoder", "safety_checker"):
            module = getattr(self, attr, None)
            if module is not None and hasattr(module, "to"):
                if torch_dtype is not None and attr != "vocoder":
                    module.to(device=torch_device, dtype=torch_dtype)
                elif torch_device is not None:
                    module.to(device=torch_device)
        for lst_attr in ("text_encoder_list", "adapter_list"):
            for module in getattr(self, lst_attr, None) or []:
                if module is not None and hasattr(module, "to"):
                    if torch_dtype is not None:
                        module.to(device=torch_device, dtype=torch_dtype)
                    elif torch_device is not None:
                        module.to(device=torch_device)
        if torch_device is not None:
            self._arrietty_device = torch.device(torch_device)
        return self

    AuffusionPipeline.to = _auffusion_to
    AuffusionPipeline._execution_device = property(
        lambda self: getattr(self, "_arrietty_device", next(self.unet.parameters()).device)
    )

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    pipe = AuffusionPipeline.from_pretrained(args.checkpoint).to(device)
    backbone = _extract_torch_module(pipe, ("unet", "transformer", "model"))
    gen = torch.Generator(device=device).manual_seed(int(args.seed))
    with _optimize_context(backbone, args, device), torch.inference_mode():
        out = pipe(prompt=args.prompt or "Warm piano chords", num_inference_steps=10, generator=gen)
    audio = out.audios[0] if hasattr(out, "audios") else out[0]
    if hasattr(audio, "detach"):
        audio = audio.detach().cpu().numpy()
    audio = np.asarray(audio, dtype=np.float32).squeeze()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.output, audio, 16000)


def run_mmaudio(args: argparse.Namespace) -> None:
    _reject_unapplied_optimization(args, reason="upstream MMAudio demo.py runs in a separate subprocess")
    repo = _find_upstream("MMAudio", upstream_source=args.upstream_source, checkpoint=args.checkpoint)
    vmap = {
        "mmaudio_large_44k_v2": "large_44k_v2",
        "mmaudio_large_44k": "large_44k",
        "mmaudio_medium_44k": "medium_44k",
        "mmaudio_small_44k": "small_44k",
        "mmaudio_small_16k": "small_16k",
    }
    variant = vmap.get(args.variant, "large_44k_v2")
    with tempfile.TemporaryDirectory() as td:
        cmd = [
            sys.executable,
            str(repo / "demo.py"),
            "--variant",
            variant,
            "--prompt",
            args.prompt or "Warm piano and room ambience",
            "--duration",
            "4.0",
            "--num_steps",
            "8",
            "--seed",
            str(args.seed),
            "--skip_video_composite",
            "--output",
            td,
        ]
        if args.input and Path(args.input).is_file():
            cmd.extend(["--video", args.input])
        env = {**os.environ, "PYTHONPATH": _pythonpath_with(repo)}
        _run_subprocess(cmd, cwd=repo, env=env)
        audios = sorted(Path(td).glob("*.flac")) + sorted(Path(td).glob("*.wav"))
        if not audios:
            raise RuntimeError(f"MMAudio produced no audio in {td}")
        _copy_audio_as_wav(audios[0], Path(args.output))


def run_hunyuanvideo_foley(args: argparse.Namespace) -> None:
    import torch

    from arrietty.training.music_captioning_classic_models import _ensure_transformers_prune_compat

    _ensure_transformers_prune_compat()
    try:
        import transformers as _tf

        for _cls_name in ("SiglipModel", "Siglip2Model", "CLIPModel"):
            _cls = getattr(_tf, _cls_name, None)
            if _cls is None:
                continue
            for _meth in ("get_image_features", "get_text_features"):
                _orig = getattr(_cls, _meth, None)
                if callable(_orig) and not getattr(_orig, "_arrietty_tensor_compat", False):
                    def _unwrap(self, *a, _fn=_orig, **kw):
                        out = _fn(self, *a, **kw)
                        if not isinstance(out, torch.Tensor):
                            po = getattr(out, "pooler_output", None)
                            if isinstance(po, torch.Tensor):
                                return po
                            if isinstance(out, (tuple, list)) and out and isinstance(out[0], torch.Tensor):
                                return out[0]
                        return out

                    _unwrap._arrietty_tensor_compat = True
                    setattr(_cls, _meth, _unwrap)
    except Exception:
        pass
    repo = _find_upstream(
        "HunyuanVideo-Foley", upstream_source=args.upstream_source, checkpoint=args.checkpoint
    )
    sys.path.insert(0, str(repo))
    from infer import infer, load_model, set_manual_seed

    set_manual_seed(int(args.seed))
    ckpt = Path(args.checkpoint)
    cfg_path = ckpt / "config_xl.yaml" if (ckpt / "config_xl.yaml").is_file() else ckpt / "config.yaml"
    if not cfg_path.is_file():
        cfg_path = repo / "configs" / "hunyuanvideo-foley-xxl.yaml"
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model_dict, cfg = load_model(str(ckpt), str(cfg_path), device)
    backbone = _extract_torch_module(model_dict, ("foley_model", "model", "dit", "transformer"))
    with _optimize_context(backbone, args, str(device)), torch.inference_mode():
        audio, sr = infer(
            args.input,
            args.prompt or "Warm studio foley ambience",
            model_dict,
            cfg,
            guidance_scale=4.5,
            num_inference_steps=10,
        )
    if audio.ndim == 1:
        audio = audio.unsqueeze(0)
    from arrietty.training.runtime_io import save_audio_tensor

    save_audio_tensor(args.output, audio, int(sr))


def _resolve_thinksound_model_ckpt(ckpt: Path) -> Path:
    if ckpt.is_file():
        return ckpt
    ckpt_dir = ckpt if ckpt.is_dir() else ckpt.parent
    if (ckpt_dir / "thinksound_light.ckpt").is_file():
        return ckpt_dir / "thinksound_light.ckpt"
    if (ckpt_dir / "thinksound.ckpt").is_file():
        return ckpt_dir / "thinksound.ckpt"
    return ckpt


def _build_thinksound_sitecustomize() -> str:
    return (
        "try:\n"
        "    import wandb as _wb\n"
        "except Exception:\n"
        "    import importlib.machinery as _ilm\n"
        "    import sys as _sys\n"
        "    import types as _types\n"
        "    for _k in [k for k in list(_sys.modules) if k == 'wandb' or k.startswith('wandb.')]:\n"
        "        _sys.modules.pop(_k, None)\n"
        "    _wb = _types.ModuleType('wandb')\n"
        "    _wb.__spec__ = _ilm.ModuleSpec('wandb', None, is_package=True)\n"
        "    _wb.__path__ = []\n"
        "    _wb.__version__ = '0.0.0'\n"
        "    _wb.run = None\n"
        "    _wb.config = {}\n"
        "    _wb.init = lambda *a, **kw: None\n"
        "    _wb.log = lambda *a, **kw: None\n"
        "    _wb.finish = lambda *a, **kw: None\n"
        "    _wb.watch = lambda *a, **kw: None\n"
        "    _wb.Audio = lambda *a, **kw: None\n"
        "    _wb.Image = lambda *a, **kw: None\n"
        "    _wb.Table = lambda *a, **kw: None\n"
        "    _wb.Settings = lambda *a, **kw: None\n"
        "    class _DummyRun:\n"
        "        pass\n"
        "    _wb_sdk = _types.ModuleType('wandb.sdk')\n"
        "    _wb_sdk.__spec__ = _ilm.ModuleSpec('wandb.sdk', None, is_package=True)\n"
        "    _wb_sdk.__path__ = []\n"
        "    _wb_run = _types.ModuleType('wandb.sdk.wandb_run')\n"
        "    _wb_run.__spec__ = _ilm.ModuleSpec('wandb.sdk.wandb_run', None)\n"
        "    _wb_run.Run = _DummyRun\n"
        "    _wb.sdk = _wb_sdk\n"
        "    _wb_sdk.wandb_run = _wb_run\n"
        "    _sys.modules['wandb'] = _wb\n"
        "    _sys.modules['wandb.sdk'] = _wb_sdk\n"
        "    _sys.modules['wandb.sdk.wandb_run'] = _wb_run\n"
        "try:\n"
        "    import os as _os\n"
        "    import torch as _t\n"
        "    if _os.environ.get('ARRIETTY_THINKSOUND_CPU_INIT') == '1':\n"
        "        _orig_sdd = getattr(_t, 'set_default_device', None)\n"
        "        if callable(_orig_sdd) and not getattr(_orig_sdd, '_arrietty_cpu_init', False):\n"
        "            def _safe_sdd(device):\n"
        "                if isinstance(device, str) and device.startswith('cuda'):\n"
        "                    return None\n"
        "                if isinstance(device, _t.device) and device.type == 'cuda':\n"
        "                    return None\n"
        "                return _orig_sdd(device)\n"
        "            _safe_sdd._arrietty_cpu_init = True\n"
        "            _t.set_default_device = _safe_sdd\n"
        "    if _os.environ.get('ARRIETTY_THINKSOUND_CPU_LOAD') == '1':\n"
        "        _orig_tload = getattr(_t, 'load', None)\n"
        "        if callable(_orig_tload) and not getattr(_orig_tload, '_arrietty_cpu_load', False):\n"
        "            _model_ckpt_target = _os.environ.get('ARRIETTY_THINKSOUND_MODEL_CKPT', '')\n"
        "            def _safe_tload(f, *a, **kw):\n"
        "                if not a and 'map_location' not in kw:\n"
        "                    kw['map_location'] = 'cpu'\n"
        "                out = _orig_tload(f, *a, **kw)\n"
        "                if (\n"
        "                    _model_ckpt_target\n"
        "                    and isinstance(f, (str, _os.PathLike))\n"
        "                    and _os.path.realpath(str(f)) == _model_ckpt_target\n"
        "                    and isinstance(out, dict)\n"
        "                    and isinstance(out.get('state_dict'), dict)\n"
        "                ):\n"
        "                    sd = out['state_dict']\n"
        "                    for _pfx in ('diffusion.', 'diffusion_ema.ema_model.'):\n"
        "                        if any(k.startswith(_pfx) for k in sd):\n"
        "                            return {k[len(_pfx):]: v for k, v in sd.items() if k.startswith(_pfx)}\n"
        "                    return sd\n"
        "                return out\n"
        "            _safe_tload._arrietty_cpu_load = True\n"
        "            _t.load = _safe_tload\n"
        "except Exception:\n"
        "    pass\n"
        "try:\n"
        "    import os as _os\n"
        "    import torch as _t\n"
        "    import transformers as _tf\n"
        "    for _cls_name in ('CLIPModel', 'SiglipModel', 'Siglip2Model'):\n"
        "        _cls = getattr(_tf, _cls_name, None)\n"
        "        if _cls is None:\n"
        "            continue\n"
        "        for _meth in ('get_image_features', 'get_text_features'):\n"
        "            _orig = getattr(_cls, _meth, None)\n"
        "            if callable(_orig) and not getattr(_orig, '_arrietty_tensor_compat', False):\n"
        "                def _unwrap(self, *a, _fn=_orig, **kw):\n"
        "                    out = _fn(self, *a, **kw)\n"
        "                    if not isinstance(out, _t.Tensor):\n"
        "                        po = getattr(out, 'pooler_output', None)\n"
        "                        if isinstance(po, _t.Tensor):\n"
        "                            return po\n"
        "                        if isinstance(out, (tuple, list)) and out and isinstance(out[0], _t.Tensor):\n"
        "                            return out[0]\n"
        "                    return out\n"
        "                _unwrap._arrietty_tensor_compat = True\n"
        "                setattr(_cls, _meth, _unwrap)\n"
        "    class _SpmT5TokenizerCompat:\n"
        "        def __init__(self, spiece_path):\n"
        "            import sentencepiece as _spm\n"
        "            self._sp = _spm.SentencePieceProcessor(model_file=str(spiece_path))\n"
        "            self.pad_token_id = 0\n"
        "            self.eos_token_id = 1\n"
        "            self.unk_token_id = 2\n"
        "            self.model_max_length = 512\n"
        "            self.vocab_size = int(self._sp.get_piece_size())\n"
        "        def _encode_one(self, text, truncation=False, max_length=None, add_special_tokens=True):\n"
        "            ids = list(self._sp.encode(str(text), out_type=int))\n"
        "            if add_special_tokens:\n"
        "                ids.append(self.eos_token_id)\n"
        "            if truncation:\n"
        "                lim = int(max_length) if max_length is not None else self.model_max_length\n"
        "                if len(ids) > lim:\n"
        "                    ids = ids[:lim]\n"
        "                    if add_special_tokens and lim >= 1:\n"
        "                        ids[-1] = self.eos_token_id\n"
        "            return ids\n"
        "        def __call__(self, text, padding=False, truncation=False, max_length=None, return_tensors=None, add_special_tokens=True, **kw):\n"
        "            from transformers.tokenization_utils_base import BatchEncoding\n"
        "            single = isinstance(text, str)\n"
        "            items = [text] if single else list(text)\n"
        "            seqs = [self._encode_one(x, truncation=bool(truncation), max_length=max_length, add_special_tokens=add_special_tokens) for x in items]\n"
        "            target_len = None\n"
        "            if padding == 'max_length':\n"
        "                target_len = int(max_length) if max_length is not None else self.model_max_length\n"
        "            elif padding in (True, 'longest'):\n"
        "                target_len = max((len(s) for s in seqs), default=0)\n"
        "            input_ids = []\n"
        "            attention_mask = []\n"
        "            for s in seqs:\n"
        "                if target_len is not None and len(s) < target_len:\n"
        "                    pad_n = target_len - len(s)\n"
        "                    input_ids.append(s + [self.pad_token_id] * pad_n)\n"
        "                    attention_mask.append([1] * len(s) + [0] * pad_n)\n"
        "                else:\n"
        "                    input_ids.append(s)\n"
        "                    attention_mask.append([1] * len(s))\n"
        "            if return_tensors == 'pt':\n"
        "                data = {'input_ids': _t.tensor(input_ids, dtype=_t.long), 'attention_mask': _t.tensor(attention_mask, dtype=_t.long)}\n"
        "            elif single:\n"
        "                data = {'input_ids': input_ids[0], 'attention_mask': attention_mask[0]}\n"
        "            else:\n"
        "                data = {'input_ids': input_ids, 'attention_mask': attention_mask}\n"
        "            return BatchEncoding(data)\n"
        "        def encode(self, text, add_special_tokens=True, truncation=False, max_length=None, **kw):\n"
        "            return self._encode_one(text, truncation=bool(truncation), max_length=max_length, add_special_tokens=add_special_tokens)\n"
        "        def decode(self, token_ids, skip_special_tokens=True, **kw):\n"
        "            ids = token_ids.tolist() if hasattr(token_ids, 'tolist') else list(token_ids)\n"
        "            if skip_special_tokens:\n"
        "                ids = [int(i) for i in ids if int(i) not in (0, 1) and int(i) >= 0]\n"
        "            return self._sp.decode(ids)\n"
        "        def batch_decode(self, sequences, skip_special_tokens=True, **kw):\n"
        "            return [self.decode(s, skip_special_tokens=skip_special_tokens) for s in sequences]\n"
        "        def tokenize(self, text, **kw):\n"
        "            return list(self._sp.encode(str(text), out_type=str))\n"
        "    def _resolve_spiece(model_id):\n"
        "        p = _os.path.join(str(model_id), 'spiece.model')\n"
        "        if _os.path.isfile(p):\n"
        "            return p\n"
        "        from huggingface_hub import hf_hub_download\n"
        "        return hf_hub_download(str(model_id), 'spiece.model')\n"
        "    for _tcls_name in ('AutoTokenizer', 'T5Tokenizer', 'T5TokenizerFast'):\n"
        "        _tcls = getattr(_tf, _tcls_name, None)\n"
        "        if _tcls is None:\n"
        "            continue\n"
        "        _orig_fp = _tcls.from_pretrained.__func__\n"
        "        if getattr(_orig_fp, '_arrietty_spiece_compat', False):\n"
        "            continue\n"
        "        def _wrap_fp(cls, pretrained_model_name_or_path, *a, _fn=_orig_fp, **kw):\n"
        "            try:\n"
        "                return _fn(cls, pretrained_model_name_or_path, *a, **kw)\n"
        "            except Exception as _orig_exc:\n"
        "                try:\n"
        "                    return _SpmT5TokenizerCompat(_resolve_spiece(pretrained_model_name_or_path))\n"
        "                except Exception:\n"
        "                    raise _orig_exc\n"
        "        _wrap_fp._arrietty_spiece_compat = True\n"
        "        _tcls.from_pretrained = classmethod(_wrap_fp)\n"
        "except Exception:\n"
        "    pass\n"
    )


def run_thinksound(args: argparse.Namespace) -> None:
    import csv

    _reject_unapplied_optimization(args, reason="upstream ThinkSound CLI runs in a separate subprocess")
    repo = _find_upstream("ThinkSound", upstream_source=args.upstream_source, checkpoint=args.checkpoint)
    ckpt = Path(args.checkpoint)
    ckpt_dir = ckpt if ckpt.is_dir() else ckpt.parent
    model_ckpt = _resolve_thinksound_model_ckpt(ckpt)
    vae_ckpt = ckpt_dir / "vae.ckpt"
    synch_ckpt = ckpt_dir / "synchformer_state_dict.pth"
    model_config = repo / "ThinkSound" / "configs" / "model_configs" / "thinksound.json"
    duration_sec = 4
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        vid_dir = td_path / "videos"
        res_dir = td_path / "results"
        vid_dir.mkdir(parents=True, exist_ok=True)
        res_dir.mkdir(parents=True, exist_ok=True)
        src_video = Path(args.input) if args.input else None
        if src_video is None or not src_video.is_file():
            raise RuntimeError(f"ThinkSound requires an input video file; got {args.input!r}")
        shutil.copyfile(src_video, vid_dir / "demo.mp4")
        caption = (args.prompt or "Warm acoustic ambience").replace('"', "'").strip()
        csv_path = td_path / "cot.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["id", "caption", "caption_cot"])
            writer.writerow(["demo", caption, caption])
        shim_dir = td_path / "_shims"
        torio_dir = shim_dir / "torio"
        torio_dir.mkdir(parents=True, exist_ok=True)
        (torio_dir / "__init__.py").write_text("", encoding="utf-8")
        (torio_dir / "io.py").write_text(
            "import torch\n"
            "\n"
            "def _load_video_frames(path):\n"
            "    try:\n"
            "        from torchvision.io import read_video\n"
            "        vframes, _, _ = read_video(str(path), pts_unit='sec')\n"
            "        if vframes.numel() > 0:\n"
            "            return vframes.permute(0, 3, 1, 2).contiguous()\n"
            "    except Exception:\n"
            "        pass\n"
            "    try:\n"
            "        import cv2, numpy as np\n"
            "        cap = cv2.VideoCapture(str(path))\n"
            "        frames = []\n"
            "        while True:\n"
            "            ok, frm = cap.read()\n"
            "            if not ok:\n"
            "                break\n"
            "            frames.append(cv2.cvtColor(frm, cv2.COLOR_BGR2RGB))\n"
            "        cap.release()\n"
            "        if frames:\n"
            "            arr = np.stack(frames, axis=0)\n"
            "            return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()\n"
            "    except Exception:\n"
            "        pass\n"
            "    return torch.zeros((32, 3, 224, 224), dtype=torch.uint8)\n"
            "\n"
            "class StreamingMediaDecoder:\n"
            "    def __init__(self, src, *args, **kwargs):\n"
            "        self._src = str(src)\n"
            "        self._streams = []\n"
            "        self._chunks = []\n"
            "    def add_basic_video_stream(self, frames_per_chunk=32, frame_rate=None, format='rgb24', **kwargs):\n"
            "        self._streams.append(int(frames_per_chunk))\n"
            "    def fill_buffer(self):\n"
            "        frames = _load_video_frames(self._src)\n"
            "        n = frames.shape[0]\n"
            "        self._chunks = []\n"
            "        for target in self._streams:\n"
            "            idx = torch.linspace(0, max(n - 1, 0), max(target, 1)).long()\n"
            "            self._chunks.append(frames.index_select(0, idx))\n"
            "    def pop_chunks(self):\n"
            "        return self._chunks\n",
            encoding="utf-8",
        )
        (shim_dir / "sitecustomize.py").write_text(
            _build_thinksound_sitecustomize(),
            encoding="utf-8",
        )
        env = {
            **os.environ,
            "PYTHONPATH": _pythonpath_with(shim_dir, repo),
            "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
            "WANDB_MODE": "disabled",
            "WANDB_DISABLED": "true",
            "ARRIETTY_THINKSOUND_CPU_INIT": "1",
            "ARRIETTY_THINKSOUND_CPU_LOAD": "1",
            "ARRIETTY_THINKSOUND_MODEL_CKPT": os.path.realpath(str(model_ckpt)),
        }
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        extract_cmd = [
            sys.executable,
            str(repo / "extract_latents.py"),
            "--root",
            str(vid_dir),
            "--tsv_path",
            str(csv_path),
            "--save-dir",
            str(res_dir),
            "--duration_sec",
            str(duration_sec),
            "--synchformer_ckpt",
            str(synch_ckpt),
            "--use_half",
        ]
        _run_subprocess(extract_cmd, cwd=repo, env=env)
        predict_cmd = [
            sys.executable,
            str(repo / "predict.py"),
            "--model-config",
            str(model_config),
            "--ckpt-dir",
            str(model_ckpt),
            "--pretransform-ckpt-path",
            str(vae_ckpt),
            "--duration-sec",
            str(duration_sec),
            "--results-dir",
            str(res_dir),
            "--save-dir",
            str(res_dir),
            "--seed",
            str(args.seed),
        ]
        _run_subprocess(predict_cmd, cwd=repo, env=env)
        audios = sorted(res_dir.rglob("*.wav")) + sorted(res_dir.rglob("*.flac"))
        if not audios:
            raise RuntimeError(f"ThinkSound produced no audio in {res_dir}")
        _copy_audio_as_wav(audios[0], Path(args.output))


def run_jam_0_5(args: argparse.Namespace) -> None:
    _reject_unapplied_optimization(args, reason="upstream JAM-0.5 CLI runs in a separate subprocess")
    repo = _find_upstream("jamify", upstream_source=args.upstream_source, checkpoint=args.checkpoint)
    ckpt = Path(args.checkpoint)
    ckpt_file = ckpt / "jam-0_5.safetensors" if ckpt.is_dir() else ckpt
    with tempfile.TemporaryDirectory() as td:
        lrc_file = Path(td) / "lyrics.txt"
        lrc_file.write_text(args.lyrics or "Warm piano plays under morning light", encoding="utf-8")
        jam_shim = (
            "import runpy, sys\n"
            "from arrietty.transformers_compat import install_wav2vec2_conformer_compat\n"
            "install_wav2vec2_conformer_compat()\n"
            "from transformers.models.llama.modeling_llama import LlamaDecoderLayer\n"
            "_orig_ldl = LlamaDecoderLayer.forward\n"
            "def _tuple_ldl(self, *a, **kw):\n"
            "    out = _orig_ldl(self, *a, **kw)\n"
            "    return out if isinstance(out, tuple) else (out,)\n"
            "LlamaDecoderLayer.forward = _tuple_ldl\n"
            "sys.argv = ['jam.infer'] + sys.argv[1:]\n"
            "runpy.run_module('jam.infer', run_name='__main__')\n"
        )
        cmd = [
            sys.executable,
            "-c",
            jam_shim,
            f"evaluation.checkpoint_path={ckpt_file}",
            f"evaluation.output_dir={td}",
            f"evaluation.seed={args.seed}",
            "evaluation.sample_kwargs.steps=10",
            "evaluation.num_samples=1",
        ]
        env = {
            **os.environ,
            "PYTHONPATH": _pythonpath_with(repo / "externals" / "DeepPhonemizer", repo / "src", repo),
        }
        pre_outputs = (
            {p.resolve() for p in (repo / "outputs").rglob("*") if p.is_file()}
            if (repo / "outputs").exists()
            else set()
        )
        _run_subprocess(cmd, cwd=repo, env=env)
        audios: list[Path] = []
        for pat in ("*.wav", "*.flac", "*.mp3", "*.ogg"):
            audios.extend(sorted(Path(td).rglob(pat), key=lambda p: p.stat().st_mtime_ns))
        if not audios and (repo / "outputs").exists():
            fresh: list[Path] = []
            for pat in ("*.wav", "*.flac", "*.mp3", "*.ogg"):
                for cand in (repo / "outputs").rglob(pat):
                    if cand.resolve() not in pre_outputs:
                        fresh.append(cand)
            audios.extend(sorted(fresh, key=lambda p: p.stat().st_mtime_ns))
        if not audios:
            raise RuntimeError(f"JAM-0.5 produced no audio in {td}")
        _copy_audio_as_wav(audios[-1], Path(args.output))


def run_make_an_audio_2(args: argparse.Namespace) -> None:
    _reject_unapplied_optimization(args, reason="upstream Make-An-Audio-2 gen_wav.py runs in a separate subprocess")
    repo = _find_upstream(
        "Make-An-Audio-2", upstream_source=args.upstream_source, checkpoint=args.checkpoint
    )
    ckpt = Path(args.checkpoint)
    ckpt_file = ckpt / "maa2.ckpt" if ckpt.is_dir() else ckpt
    useful = repo / "useful_ckpts"
    useful.mkdir(parents=True, exist_ok=True)
    target_ckpt = useful / "maa2.ckpt"
    resolved_src = ckpt_file.resolve()
    same_target = target_ckpt.exists() and not target_ckpt.is_symlink() and target_ckpt.resolve() == resolved_src
    if not same_target:
        if target_ckpt.is_symlink() or target_ckpt.exists():
            target_ckpt.unlink()
        try:
            target_ckpt.symlink_to(resolved_src)
        except OSError:
            shutil.copyfile(resolved_src, target_ckpt)
    prompt = args.prompt or "Warm piano chords"
    struct_prompt = f"<{prompt}& all>"
    with tempfile.TemporaryDirectory() as td:
        out_prefix = Path(td) / "out"
        maa_shim = (
            "import os, pickle, runpy, sys, types, torch\n"
            "import pytorch_lightning.utilities.rank_zero as _rz\n"
            "_dist_mod = types.ModuleType('pytorch_lightning.utilities.distributed')\n"
            "_dist_mod.rank_zero_only = _rz.rank_zero_only\n"
            "sys.modules['pytorch_lightning.utilities.distributed'] = _dist_mod\n"
            "_orig_load = torch.load\n"
            "def _compat_load(*a, **kw):\n"
            "    if 'weights_only' in kw:\n"
            "        return _orig_load(*a, **kw)\n"
            "    try:\n"
            "        return _orig_load(*a, weights_only=True, **kw)\n"
            "    except (pickle.UnpicklingError, RuntimeError):\n"
            "        if os.environ.get('ARRIETTY_ALLOW_LEGACY_PICKLE', '1') == '0':\n"
            "            raise\n"
            "        return _orig_load(*a, weights_only=False, **kw)\n"
            "torch.load = _compat_load\n"
            "sys.argv = sys.argv[1:]\n"
            "runpy.run_path(sys.argv[0], run_name='__main__')\n"
        )
        cmd = [
            sys.executable,
            "-c",
            maa_shim,
            str(repo / "scripts" / "gen_wav.py"),
            "--prompt",
            prompt,
            "--struct_prompt",
            struct_prompt,
            "--ddim_steps",
            "10",
            "--duration",
            "4",
            "--save_name",
            str(out_prefix),
        ]
        env = {**os.environ, "PYTHONPATH": _pythonpath_with(repo)}
        pre_gen = (
            {p.resolve() for p in (repo / "gen_wav").rglob("*.wav") if p.is_file()}
            if (repo / "gen_wav").exists()
            else set()
        )
        _run_subprocess(cmd, cwd=repo, env=env)
        audios = sorted(Path(td).rglob("*.wav"), key=lambda p: p.stat().st_mtime_ns)
        if not audios and (repo / "gen_wav").exists():
            fresh = [p for p in (repo / "gen_wav").rglob("*.wav") if p.resolve() not in pre_gen]
            audios.extend(sorted(fresh, key=lambda p: p.stat().st_mtime_ns))
        if not audios:
            raise RuntimeError(f"Make-An-Audio-2 produced no audio in {td}")
        _copy_audio_as_wav(audios[-1], Path(args.output))


def run_melodyflow(args: argparse.Namespace) -> None:
    import pickle
    import torch

    _install_xformers_sdpa_shim()
    _orig_torch_load = torch.load

    def _compat_torch_load(*a, **kw):
        if "weights_only" in kw:
            return _orig_torch_load(*a, **kw)
        try:
            return _orig_torch_load(*a, weights_only=True, **kw)
        except (pickle.UnpicklingError, RuntimeError):
            if os.environ.get("ARRIETTY_ALLOW_LEGACY_PICKLE", "1") == "0":
                raise
            return _orig_torch_load(*a, weights_only=False, **kw)

    torch.load = _compat_torch_load
    try:
        repo = _find_upstream(
            "MelodyFlow", upstream_source=args.upstream_source, checkpoint=args.checkpoint
        )
        sys.path.insert(0, str(repo))
        from audiocraft.models import MelodyFlow

        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = MelodyFlow.get_pretrained(args.checkpoint, device=device)
        model.set_generation_params(solver="euler", steps=10, duration=4.0)
        backbone = _extract_torch_module(model, ("lm", "model", "transformer"))
        torch.manual_seed(int(args.seed))
        with _optimize_context(backbone, args, str(device)), torch.inference_mode():
            wav = model.generate([args.prompt or "Warm piano chords in C major"])[0].detach().cpu()
        from arrietty.training.runtime_io import save_audio_tensor

        save_audio_tensor(args.output, wav, int(model.sample_rate))
    finally:
        torch.load = _orig_torch_load


def run_so_vits_svc(args: argparse.Namespace) -> None:
    _reject_unapplied_optimization(args, reason="upstream so-vits-svc inference_main.py runs in a separate subprocess")
    repo = _find_upstream("so-vits-svc", upstream_source=args.upstream_source, checkpoint=args.checkpoint)
    ckpt = Path(args.checkpoint)
    model_path = ckpt / "G_0.pth" if ckpt.is_dir() else ckpt
    cfg_path = model_path.parent / "config.json"
    if not cfg_path.is_file() or cfg_path.stat().st_size == 0:
        src_cfg = repo / "configs_template" / "config_template.json"
        if not src_cfg.is_file():
            src_cfg = repo / "configs" / "config.json"
        if not src_cfg.is_file() or src_cfg.stat().st_size == 0:
            raise FileNotFoundError(
                f"so-vits-svc config template not found near {model_path} or {src_cfg}"
            )
        cfg_data = json.loads(src_cfg.read_text(encoding="utf-8"))
        cfg_data.setdefault("model", {})["speech_encoder"] = "hubertsoft"
        cfg_data["model"]["ssl_dim"] = 256
        cfg_data["model"]["gin_channels"] = 256
        if not cfg_data.get("spk"):
            cfg_data["spk"] = {"spk0": 0}
        cfg_path = model_path.parent / "config.json"
        cfg_path.write_text(json.dumps(cfg_data, indent=2), encoding="utf-8")
    else:
        cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
    spk_name = next(iter((cfg_data.get("spk") or {"spk0": 0}).keys()))
    import uuid

    raw_dir = repo / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    src_wav = Path(args.input)
    run_tok = uuid.uuid4().hex[:8]
    staged = raw_dir / f"arrietty_in_{args.seed}_{run_tok}.wav"
    shutil.copyfile(src_wav, staged)
    try:
        sv_shim = (
            "import runpy, sys, torchaudio; "
            "torchaudio.set_audio_backend = getattr(torchaudio, 'set_audio_backend', lambda *a, **k: None); "
            "sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')"
        )
        cmd = [
            sys.executable,
            "-c",
            sv_shim,
            str(repo / "inference_main.py"),
            "-m",
            str(model_path),
            "-c",
            str(cfg_path),
            "-n",
            staged.name,
            "-t",
            "0",
            "-s",
            spk_name,
            "-f0p",
            "pm",
        ]
        env = {**os.environ, "PYTHONPATH": _pythonpath_with(repo)}
        _run_subprocess(cmd, cwd=repo, env=env)
        results = sorted(
            list((repo / "results").glob(f"*{staged.stem}*.flac"))
            + list((repo / "results").glob(f"*{staged.stem}*.wav")),
            key=lambda p: p.stat().st_mtime_ns,
        )
        if not results:
            raise RuntimeError(f"so-vits-svc produced no output under {repo / 'results'}")
        _copy_audio_as_wav(results[-1], Path(args.output))
    finally:
        staged.unlink(missing_ok=True)


def run_mmt(args: argparse.Namespace) -> None:
    repo = _find_upstream("mmt", upstream_source=args.upstream_source, checkpoint=args.checkpoint)
    ckpt = Path(args.checkpoint)
    script = (
        "import inspect as _ins, json, pathlib, sys, torch, torch.nn.functional as F\n"
        "import x_transformers as _xt\n"
        "import x_transformers.autoregressive_wrapper as aw\n"
        "if not hasattr(_xt.Decoder, 'has_pos_emb'):\n"
        "    _xt.Decoder.has_pos_emb = property(lambda self: bool(getattr(self, 'rotary_pos_emb', None) or getattr(self, 'rel_pos', None) or getattr(self, 'alibi_pos_bias', None)))\n"
        "setattr(aw, 'ENTMAX_ALPHA', getattr(aw, 'ENTMAX_ALPHA', 1.3))\n"
        "setattr(aw, 'entmax', getattr(aw, 'entmax', lambda x, dim=-1, **kw: F.softmax(x, dim=dim)))\n"
        "if hasattr(aw, 'top_k') and 'thres' not in _ins.signature(aw.top_k).parameters:\n"
        "    _orig_top_k = aw.top_k\n"
        "    def _compat_top_k(logits, thres=0.9, **kw):\n"
        "        return _orig_top_k(logits, frac_num_tokens=max(1e-6, min(1.0, 1.0 - float(thres))), **kw)\n"
        "    aw.top_k = _compat_top_k\n"
        "import music_x_transformers, representation\n"
        "ckpt_arg = pathlib.Path(sys.argv[1])\n"
        "ckpt_dir = ckpt_arg.parent.parent if (ckpt_arg.is_file() and ckpt_arg.parent.name == 'checkpoints') else (ckpt_arg.parent if ckpt_arg.is_file() else ckpt_arg)\n"
        "out_mid = pathlib.Path(sys.argv[2])\n"
        "dev_str = sys.argv[3]\n"
        "seed = int(sys.argv[4])\n"
        "torch.manual_seed(seed)\n"
        "device = torch.device(dev_str if (dev_str != 'cuda' or torch.cuda.is_available()) else 'cpu')\n"
        "train_args_path = ckpt_dir / 'train-args.json'\n"
        "if not train_args_path.is_file():\n"
        "    raise FileNotFoundError(f'MMT checkpoint directory is missing train-args.json: {train_args_path}')\n"
        "train_args = json.loads(train_args_path.read_text(encoding='utf-8'))\n"
        "enc_path = ckpt_dir / 'encoding.json'\n"
        "encoding = representation.load_encoding(enc_path) if enc_path.is_file() else representation.get_encoding()\n"
        "model = music_x_transformers.MusicXTransformer(\n"
        "    dim=int(train_args.get('dim', 512)),\n"
        "    encoding=encoding,\n"
        "    depth=int(train_args.get('layers', 6)),\n"
        "    heads=int(train_args.get('heads', 8)),\n"
        "    max_seq_len=int(train_args.get('max_seq_len', 1024)),\n"
        "    max_beat=int(train_args.get('max_beat', 256)),\n"
        "    rotary_pos_emb=bool(train_args.get('rel_pos_emb', False)),\n"
        "    use_abs_pos_emb=bool(train_args.get('abs_pos_emb', True)),\n"
        "    emb_dropout=float(train_args.get('dropout', 0.2)),\n"
        "    attn_dropout=float(train_args.get('dropout', 0.2)),\n"
        "    ff_dropout=float(train_args.get('dropout', 0.2)),\n"
        ")\n"
        "if ckpt_arg.is_file():\n"
        "    ckpt_file = ckpt_arg\n"
        "else:\n"
        "    ckpt_file = ckpt_dir / 'checkpoints' / 'best_model.pt'\n"
        "    if not ckpt_file.is_file():\n"
        "        cands = list((ckpt_dir / 'checkpoints').glob('*.pt')) + list(ckpt_dir.glob('*.pt'))\n"
        "        if not cands:\n"
        "            raise FileNotFoundError(f'MMT checkpoint file not found under {ckpt_dir}')\n"
        "        ckpt_file = max(cands, key=lambda p: (p.stat().st_mtime_ns, p.name))\n"
        "state = torch.load(ckpt_file, map_location='cpu', weights_only=True)\n"
        "model.load_state_dict(state)\n"
        "del state\n"
        "model.eval()\n"
        "import os as _os\n"
        "from contextlib import nullcontext as _nullctx\n"
        "from types import SimpleNamespace as _NS\n"
        "_qmode = _os.environ.get('ARRIETTY_OPT_QUANTIZATION_MODE', 'none') or 'none'\n"
        "_swap = int(_os.environ.get('ARRIETTY_OPT_BLOCK_SWAP_COUNT', '0') or '0')\n"
        "_res_blocks = int(_os.environ.get('ARRIETTY_OPT_RESIDENT_BLOCKS', '-1') or '-1')\n"
        "_res_frac = float(_os.environ.get('ARRIETTY_OPT_RESIDENT_FRACTION', '1.0') or '1.0')\n"
        "_opt_ctx = _nullctx()\n"
        "_move_unswapped = None\n"
        "if _qmode != 'none' or _swap > 0 or _res_blocks >= 0 or _res_frac < 1.0:\n"
        "    from arrietty.training.model_optimization import (\n"
        "        freeze_loaded_model as _flm,\n"
        "        move_unswapped_to_device as _move_unswapped,\n"
        "        optimize_loaded_model as _olm,\n"
        "    )\n"
        "    _cfg = _NS(trainer=_NS(\n"
        "        backend='mmt', quantization_mode=_qmode, quantize_frozen_only=True,\n"
        "        quantization_fail_if_unsupported=_os.environ.get('ARRIETTY_OPT_Q_FAIL', '1') == '1',\n"
        "        gradient_checkpointing=False, block_swap_count=_swap,\n"
        "        block_swap_resident_blocks=_res_blocks, block_swap_resident_fraction=_res_frac,\n"
        "        block_swap_pin_memory=False,\n"
        "        block_swap_fail_if_unsupported=_os.environ.get('ARRIETTY_OPT_SWAP_FAIL', '1') == '1',\n"
        "    ))\n"
        "    _flm(model)\n"
        "    _opt_ctx = _olm(model, _cfg, device=device, mode='infer')\n"
        "sos = encoding['type_code_map']['start-of-song']\n"
        "eos = encoding['type_code_map']['end-of-song']\n"
        "tgt_start = torch.zeros((1, 1, 6), dtype=torch.long, device=device)\n"
        "tgt_start[:, 0, 0] = sos\n"
        "with _opt_ctx as _opt_session, torch.no_grad():\n"
        "    if _move_unswapped is not None:\n"
        "        _move_unswapped(model, device, _opt_session)\n"
        "    else:\n"
        "        model.to(device)\n"
        "    generated = model.generate(\n"
        "        tgt_start,\n"
        "        64,\n"
        "        eos_token=eos,\n"
        "        temperature=1.0,\n"
        "        filter_logits_fn='top_k',\n"
        "        filter_thres=0.9,\n"
        "        monotonicity_dim=('type', 'beat'),\n"
        "    )\n"
        "generated_np = torch.cat((tgt_start, generated), 1).cpu().numpy()\n"
        "music = representation.decode(generated_np[0], encoding)\n"
        "out_mid.parent.mkdir(parents=True, exist_ok=True)\n"
        "music.write(out_mid)\n"
    )
    device = args.device or "cuda"
    qmode, swap_count, res_blocks, res_frac, q_fail, swap_fail = _optimization_request(args)
    cmd = [sys.executable, "-c", script, str(ckpt), str(args.output), str(device), str(args.seed)]
    src_root = Path(__file__).resolve().parents[2]
    env = {
        **os.environ,
        "PYTHONPATH": _pythonpath_with(repo / "mmt", repo, src_root),
        "ARRIETTY_OPT_QUANTIZATION_MODE": qmode,
        "ARRIETTY_OPT_BLOCK_SWAP_COUNT": str(swap_count),
        "ARRIETTY_OPT_RESIDENT_BLOCKS": str(res_blocks),
        "ARRIETTY_OPT_RESIDENT_FRACTION": str(res_frac),
        "ARRIETTY_OPT_Q_FAIL": "1" if q_fail else "0",
        "ARRIETTY_OPT_SWAP_FAIL": "1" if swap_fail else "0",
    }
    _run_subprocess(cmd, cwd=repo, env=env)


def _extract_torch_module(obj, attr_names: tuple[str, ...]):
    """Locate the first torch.nn.Module directly on obj or via attr/dict lookup."""
    import torch

    if isinstance(obj, torch.nn.Module):
        return obj
    if isinstance(obj, dict):
        for key in attr_names:
            cand = obj.get(key)
            if isinstance(cand, torch.nn.Module):
                return cand
    for key in attr_names:
        cand = getattr(obj, key, None)
        if isinstance(cand, torch.nn.Module):
            return cand
    return None


def _optimization_request(args: argparse.Namespace) -> tuple[str, int, int, float, bool, bool]:
    qmode = str(getattr(args, "quantization_mode", "none") or "none")
    swap_count = int(getattr(args, "block_swap_count", 0) or 0)
    res_blocks = int(getattr(args, "block_swap_resident_blocks", -1))
    res_frac = float(getattr(args, "block_swap_resident_fraction", 1.0))
    q_fail = not bool(getattr(args, "allow_unsupported_quantization", False))
    swap_fail = not bool(getattr(args, "allow_unsupported_block_swap", False))
    return qmode, swap_count, res_blocks, res_frac, q_fail, swap_fail


def _reject_unapplied_optimization(args: argparse.Namespace, *, reason: str) -> None:
    qmode, swap_count, res_blocks, res_frac, q_fail, swap_fail = _optimization_request(args)
    wants_quant = qmode != "none"
    wants_swap = swap_count > 0 or res_blocks >= 0 or res_frac < 1.0
    if wants_quant and q_fail:
        raise RuntimeError(f"{args.backend}: quantization_mode={qmode!r} cannot be applied ({reason}).")
    if wants_swap and swap_fail:
        raise RuntimeError(f"{args.backend}: transformer block swap cannot be applied ({reason}).")
    if wants_quant or wants_swap:
        print(f"Warning: {args.backend}: skipping requested Low-VRAM optimization ({reason}).", file=sys.stderr)


def _optimize_context(model, args: argparse.Namespace, device: str):
    """Apply Arrietty shared Low-VRAM optimization inside the built-in native runner."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    qmode, swap_count, res_blocks, res_frac, q_fail, swap_fail = _optimization_request(args)
    if qmode == "none" and swap_count <= 0 and res_blocks < 0 and res_frac >= 1.0:
        return nullcontext()
    import torch
    from arrietty.training.model_optimization import freeze_loaded_model, optimize_loaded_model
    if not isinstance(model, torch.nn.Module):
        _reject_unapplied_optimization(args, reason="loaded backbone is not an nn.Module")
        return nullcontext()
    cfg = SimpleNamespace(
        trainer=SimpleNamespace(
            backend=args.backend,
            quantization_mode=qmode,
            quantize_frozen_only=True,
            quantization_fail_if_unsupported=q_fail,
            gradient_checkpointing=False,
            block_swap_count=swap_count,
            block_swap_resident_blocks=res_blocks,
            block_swap_resident_fraction=res_frac,
            block_swap_pin_memory=False,
            block_swap_fail_if_unsupported=swap_fail,
        )
    )
    freeze_loaded_model(model)
    return optimize_loaded_model(model, cfg, device=torch.device(device), mode="infer")


def run_moss_soundeffect_v2(args: argparse.Namespace) -> None:
    import torch

    if args.upstream_source:
        repo = _find_upstream("MOSS-TTS", upstream_source=args.upstream_source, checkpoint=args.checkpoint)
        for cand in (repo / "moss_soundeffect_v2", repo):
            if cand.is_dir():
                sys.path.insert(0, str(cand))
    try:
        from moss_soundeffect_v2 import MossSoundEffectPipeline as _PipelineCls
    except ImportError:
        from diffusers import DiffusionPipeline as _PipelineCls

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = (
        torch.bfloat16
        if str(device).startswith("cuda") and torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
        else (torch.float16 if str(device).startswith("cuda") and torch.cuda.is_available() else torch.float32)
    )
    try:
        pipe = _PipelineCls.from_pretrained(
            args.checkpoint, torch_dtype=dtype, trust_remote_code=True, local_files_only=True,
        ).to(device)
    except AttributeError as exc:
        if "MossSoundEffectPipeline" in str(exc):
            raise RuntimeError(
                "MOSS SoundEffect v2 requires the upstream OpenMOSS/MOSS-TTS checkout "
                "(set audio_midi.upstream_source to a local MOSS-TTS clone so MossSoundEffectPipeline can be imported)."
            ) from exc
        raise
    backbone = getattr(pipe, "transformer", None) or getattr(pipe, "unet", None)
    gen = torch.Generator(device=device).manual_seed(int(args.seed))
    with _optimize_context(backbone, args, device), torch.inference_mode():
        out = pipe(prompt=args.prompt or "Thunder rolling across wet cobblestones", num_inference_steps=16, generator=gen)
    audio = out.audios[0] if hasattr(out, "audios") else out[0]
    if hasattr(audio, "detach"):
        audio = audio.detach().float().cpu().numpy()
    audio = np.asarray(audio, dtype=np.float32).squeeze()
    sr = int(getattr(pipe, "sample_rate", None) or getattr(getattr(pipe, "vae", None), "sampling_rate", 48000))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.output, audio.T if audio.ndim == 2 and audio.shape[0] <= 4 else audio, sr)


def run_mimo_audio(args: argparse.Namespace) -> None:
    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if args.upstream_source:
        repo = _find_upstream("MiMo-Audio", upstream_source=args.upstream_source, checkpoint=args.checkpoint)
        sys.path.insert(0, str(repo))
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if str(device).startswith("cuda") and torch.cuda.is_available() else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint, torch_dtype=dtype, trust_remote_code=True, local_files_only=True,
    ).to(device).eval()
    torch.manual_seed(int(args.seed))
    with _optimize_context(model, args, device), torch.inference_mode():
        if hasattr(model, "generate_audio"):
            wav, sr = model.generate_audio(
                prompt=args.prompt or "Warm lo-fi Rhodes chord progression",
                input_audio=args.input or None,
                tokenizer=tokenizer,
            )
            wav_np = wav.detach().float().cpu().numpy() if hasattr(wav, "detach") else np.asarray(wav, dtype=np.float32)
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            sf.write(args.output, wav_np.squeeze(), int(sr))
            return
        if args.upstream_source:
            raise RuntimeError(
                "Loaded MiMo-Audio Hugging Face checkpoint does not expose generate_audio() on AutoModelForCausalLM; "
                "use the upstream MiMo-Audio inference entrypoint for direct audio synthesis."
            )
        raise RuntimeError("MiMo-Audio snapshot requires upstream MiMo-Audio checkout (audio_midi.upstream_source) for audio synthesis.")


def run_kimi_audio(args: argparse.Namespace) -> None:
    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if args.upstream_source:
        repo = _find_upstream("Kimi-Audio", upstream_source=args.upstream_source, checkpoint=args.checkpoint)
        sys.path.insert(0, str(repo))
    try:
        from kimia_infer.api.kimia import KimiAudio
    except ImportError as exc:
        raise RuntimeError("Install kimia_infer or set audio_midi.upstream_source to a Kimi-Audio checkout.") from exc
    model = KimiAudio(model_path=args.checkpoint, load_detokenizer=True)
    backbone = getattr(model, "alm", None) or getattr(model, "model", None)
    messages = [{"role": "user", "message_type": "text", "content": args.prompt or "Acoustic guitar arpeggio"}]
    if args.input:
        messages.insert(0, {"role": "user", "message_type": "audio", "content": args.input})
    torch.manual_seed(int(args.seed))
    with _optimize_context(backbone, args, device), torch.inference_mode():
        wav, _text = model.generate(messages, output_type="both")
    wav_np = wav.detach().float().cpu().numpy() if hasattr(wav, "detach") else np.asarray(wav, dtype=np.float32)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.output, wav_np.squeeze(), 24000)


def run_foleyworld(args: argparse.Namespace) -> None:
    import torch

    _reject_unapplied_optimization(args, reason="upstream FoleyWorld CLI runs in a separate subprocess")
    repo = _find_upstream("FoleyWorld", upstream_source=args.upstream_source, checkpoint=args.checkpoint)
    sys.path.insert(0, str(repo))
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    script = repo / "inference.py"
    if not script.is_file():
        script = repo / "infer.py"
    if not script.is_file():
        raise FileNotFoundError(f"FoleyWorld inference script not found under {repo}")
    env = {**os.environ, "PYTHONPATH": _pythonpath_with(repo)}
    cmd = [
        sys.executable, str(script), "--checkpoint", str(args.checkpoint),
        "--video", str(args.input), "--prompt", args.prompt or "",
        "--seed", str(args.seed), "--device", str(device), "--output", str(args.output),
    ]
    _run_subprocess(cmd, cwd=repo, env=env)


def run_controlfoley(args: argparse.Namespace) -> None:
    import torch
    from diffusers import DiffusionPipeline

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if str(device).startswith("cuda") and torch.cuda.is_available() else torch.float32
    if args.upstream_source:
        repo = _find_upstream("ControlFoley", upstream_source=args.upstream_source, checkpoint=args.checkpoint)
        sys.path.insert(0, str(repo))
    pipe = DiffusionPipeline.from_pretrained(
        args.checkpoint, torch_dtype=dtype, trust_remote_code=True, local_files_only=True,
    ).to(device)
    backbone = getattr(pipe, "transformer", None) or getattr(pipe, "unet", None)
    gen = torch.Generator(device=device).manual_seed(int(args.seed))
    kwargs = {"prompt": args.prompt or "", "num_inference_steps": 16, "generator": gen}
    if args.input:
        kwargs["video"] = args.input
    if getattr(args, "reference_audio", ""):
        kwargs["reference_audio"] = args.reference_audio
    with _optimize_context(backbone, args, device), torch.inference_mode():
        out = pipe(**kwargs)
    audio = out.audios[0] if hasattr(out, "audios") else out[0]
    if hasattr(audio, "detach"):
        audio = audio.detach().float().cpu().numpy()
    audio = np.asarray(audio, dtype=np.float32).squeeze()
    sr = int(getattr(pipe, "sample_rate", 44100))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.output, audio.T if audio.ndim == 2 and audio.shape[0] <= 4 else audio, sr)


def run_omniaudio_360(args: argparse.Namespace) -> None:
    _reject_unapplied_optimization(args, reason="upstream OmniAudio CLI runs in a separate subprocess")
    repo = _find_upstream("OmniAudio", upstream_source=args.upstream_source, checkpoint=args.checkpoint)
    device = args.device or "cuda"
    script = repo / "inference.py"
    if not script.is_file():
        script = repo / "demo.py"
    if not script.is_file():
        raise FileNotFoundError(f"OmniAudio inference script not found under {repo}")
    env = {**os.environ, "PYTHONPATH": _pythonpath_with(repo)}
    cmd = [
        sys.executable, str(script), "--checkpoint", str(args.checkpoint),
        "--video", str(args.input), "--prompt", args.prompt or "",
        "--seed", str(args.seed), "--device", str(device), "--output", str(args.output),
    ]
    _run_subprocess(cmd, cwd=repo, env=env)


def run_vevo_1_5(args: argparse.Namespace) -> None:
    import types
    import torch

    repo = _find_upstream("Amphion", upstream_source=args.upstream_source, checkpoint=args.checkpoint)
    sys.path.insert(0, str(repo))
    if "IPython" not in sys.modules:
        try:
            import IPython  # noqa: F401
        except ImportError:
            ipy = types.ModuleType("IPython")
            ipy_disp = types.ModuleType("IPython.display")
            ipy_disp.display = lambda *a, **kw: None
            ipy_disp.Audio = lambda *a, **kw: None
            ipy.display = ipy_disp
            sys.modules["IPython"] = ipy
            sys.modules["IPython.display"] = ipy_disp
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    from models.vc.vevo.vevo_utils import VevoInferencePipeline

    ckpt = Path(args.checkpoint)
    tok_dir = ckpt / "tokenizer" / "contentstyle_fvq16384_12.5hz"
    if not tok_dir.is_dir():
        tok_dir = ckpt / "tokenizer" / "vq8192"
    fm_dir = ckpt / "acoustic_modeling" / "fm_emilia101k_sing0.4k"
    if not fm_dir.is_dir():
        fm_dir = ckpt / "acoustic_modeling" / "FM"
    pipe = VevoInferencePipeline(
        content_style_tokenizer_ckpt_path=str(tok_dir),
        flow_matching_transformer_ckpt_path=str(fm_dir),
        vocoder_ckpt_path=str(ckpt / "acoustic_modeling" / "Vocoder"),
        device=torch.device(device),
    )
    backbone = getattr(pipe, "fmt_model", None) or getattr(pipe, "flow_matching_model", None)
    ref_wav = getattr(args, "reference_audio", "") or args.input
    torch.manual_seed(int(args.seed))
    with _optimize_context(backbone, args, device), torch.inference_mode():
        wav = pipe.inference_fm(src_wav_path=args.input, timbre_ref_wav_path=ref_wav, flow_matching_steps=16)
    wav_np = wav.detach().float().cpu().numpy() if hasattr(wav, "detach") else np.asarray(wav, dtype=np.float32)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.output, wav_np.squeeze(), 24000)


def run_step_audio_editx(args: argparse.Namespace) -> None:
    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if args.upstream_source:
        repo = _find_upstream("Step-Audio-EditX", upstream_source=args.upstream_source, checkpoint=args.checkpoint)
        sys.path.insert(0, str(repo))
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if str(device).startswith("cuda") and torch.cuda.is_available() else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint, torch_dtype=dtype, trust_remote_code=True, local_files_only=True,
    ).to(device).eval()
    torch.manual_seed(int(args.seed))
    with _optimize_context(model, args, device), torch.inference_mode():
        if hasattr(model, "edit_audio"):
            wav, sr = model.edit_audio(
                source_audio=args.input,
                instruction=args.prompt or "Expressive vocal refinement",
                lyrics=args.lyrics or "",
                tokenizer=tokenizer,
            )
            wav_np = wav.detach().float().cpu().numpy() if hasattr(wav, "detach") else np.asarray(wav, dtype=np.float32)
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            sf.write(args.output, wav_np.squeeze(), int(sr))
            return
        if args.upstream_source:
            raise RuntimeError(
                "Loaded Step-Audio-EditX Hugging Face checkpoint does not expose edit_audio() on AutoModelForCausalLM; "
                "use the upstream Step-Audio-EditX inference CLI for audio editing."
            )
        raise RuntimeError("Step-Audio-EditX snapshot requires upstream Step-Audio-EditX checkout (audio_midi.upstream_source).")


def run_stable_audio_open_small(args: argparse.Namespace) -> None:
    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = Path(args.checkpoint)
    if args.upstream_source:
        repo = _find_upstream("stable-audio-tools", upstream_source=args.upstream_source, checkpoint=args.checkpoint)
        sys.path.insert(0, str(repo))
    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    cuda_index = 0
    if use_cuda:
        dev_obj = torch.device(device)
        cuda_index = dev_obj.index if dev_obj.index is not None else torch.cuda.current_device()
    dtype = (
        torch.bfloat16
        if use_cuda and torch.cuda.get_device_capability(cuda_index)[0] >= 8
        else (torch.float16 if use_cuda else torch.float32)
    )
    prompt = args.prompt or "Warm atmospheric analog synth pad with gentle percussion"
    if ckpt.is_dir() and (ckpt / "model_index.json").is_file():
        from diffusers import StableAudioPipeline

        pipe = StableAudioPipeline.from_pretrained(
            str(ckpt), torch_dtype=dtype, local_files_only=True,
        ).to(device)
        backbone = _extract_torch_module(pipe, ("transformer", "unet", "model"))
        gen = torch.Generator(device=device).manual_seed(int(args.seed))
        with _optimize_context(backbone, args, device), torch.inference_mode():
            out = pipe(
                prompt=prompt,
                num_inference_steps=8,
                audio_end_in_s=11.0,
                generator=gen,
            )
        audio = out.audios[0] if hasattr(out, "audios") else out[0]
        if hasattr(audio, "detach"):
            audio = audio.detach().float().cpu().numpy()
        audio = np.asarray(audio, dtype=np.float32).squeeze()
        sr = int(getattr(getattr(pipe, "vae", None), "sampling_rate", 44100) or 44100)
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        sf.write(args.output, audio.T if audio.ndim == 2 and audio.shape[0] <= 4 else audio, sr)
        return

    from stable_audio_tools.inference.generation import generate_diffusion_cond
    from stable_audio_tools.models.factory import create_model_from_config
    from stable_audio_tools.models.utils import load_ckpt_state_dict

    ckpt_dir = ckpt if ckpt.is_dir() else ckpt.parent
    cfg_path = ckpt_dir / "model_config.json"
    weights_path = ckpt if ckpt.is_file() else (
        ckpt_dir / "model.safetensors"
        if (ckpt_dir / "model.safetensors").is_file()
        else ckpt_dir / "model.ckpt"
    )
    if not cfg_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(
            f"Expected diffusers model_index.json or stable-audio-tools model_config.json + model.safetensors under {ckpt_dir}"
        )
    model_config = json.loads(cfg_path.read_text(encoding="utf-8"))
    model = create_model_from_config(model_config)
    model.load_state_dict(load_ckpt_state_dict(str(weights_path)), strict=True)
    model = model.to(device=device, dtype=dtype).eval()
    sr = int(model_config.get("sample_rate", 44100))
    sample_size = int(model_config.get("sample_size", sr * 11))
    backbone = _extract_torch_module(model, ("model", "transformer", "dit")) or model
    conditioning = [{"prompt": prompt, "seconds_total": min(11, max(1, sample_size // sr))}]
    with _optimize_context(backbone, args, device), torch.inference_mode():
        output = generate_diffusion_cond(
            model,
            steps=8,
            cfg_scale=1.0,
            conditioning=conditioning,
            sample_size=sample_size,
            sampler_type="pingpong",
            seed=int(args.seed),
            device=device,
        )
    audio = output[0].detach().float().cpu().numpy()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.output, audio.T if audio.ndim == 2 and audio.shape[0] <= 4 else audio, sr)


def _prepare_isolated_prismaudio_workdir(repo: Path, workdir: Path, checkpoint: str | None) -> None:
    """Link read-only upstream repo entries into an isolated per-run working directory."""
    mutable_dirs = {"videos", "cot_coarse", "results"}
    for name in mutable_dirs:
        (workdir / name).mkdir(parents=True, exist_ok=True)
    for entry in repo.iterdir():
        if entry.name in mutable_dirs:
            continue
        dst = workdir / entry.name
        try:
            os.symlink(entry, dst, target_is_directory=entry.is_dir())
        except OSError:
            if entry.is_dir():
                shutil.copytree(entry, dst, symlinks=True)
            else:
                shutil.copy2(entry, dst)
    if checkpoint:
        ckpt_path = Path(checkpoint).resolve()
        ckpts_dst = workdir / "ckpts"
        if ckpt_path.is_dir() and not ckpts_dst.exists():
            try:
                os.symlink(ckpt_path, ckpts_dst, target_is_directory=True)
            except OSError:
                pass


def run_prismaudio(args: argparse.Namespace) -> None:
    import tempfile

    _reject_unapplied_optimization(args, reason="upstream PrismAudio CLI runs in a separate subprocess")
    src_video = Path(args.input) if args.input else None
    if src_video is None or not src_video.is_file():
        raise RuntimeError(f"PrismAudio requires an input video file; got {args.input!r}")
    repo = _find_upstream("PrismAudio", upstream_source=args.upstream_source, checkpoint=args.checkpoint)
    demo_sh = repo / "scripts" / "PrismAudio" / "demo.sh"
    if not demo_sh.is_file():
        raise FileNotFoundError(
            f"PrismAudio official entrypoint scripts/PrismAudio/demo.sh not found under {repo}. "
            "Ensure the liuhuadai/ThinkSound (prismaudio branch) checkout, ckpts/PrismAudio weights, "
            "and gated T5-Gemma dependencies are staged locally."
        )
    bash_bin = shutil.which("bash")
    if not bash_bin:
        raise RuntimeError("PrismAudio scripts/PrismAudio/demo.sh requires bash in PATH.")
    cot_prompt = (args.prompt or "Synchronized natural ambient and foley audio").strip()
    env = {**os.environ, "PYTHONPATH": _pythonpath_with(repo)}
    if args.checkpoint:
        env.setdefault("PRISMAUDIO_CKPT_DIR", str(Path(args.checkpoint).resolve()))
    cmd = [bash_bin, str(demo_sh), str(src_video.resolve()), cot_prompt]
    with tempfile.TemporaryDirectory(prefix="arrietty-prismaudio-") as tmp_dir:
        run_dir = Path(tmp_dir)
        _prepare_isolated_prismaudio_workdir(repo, run_dir, args.checkpoint)
        env["PRISMAUDIO_RUN_DIR"] = str(run_dir)
        _run_subprocess(cmd, cwd=run_dir, env=env)
        search_roots = [run_dir / "results", run_dir]
        candidates: list[Path] = []
        for root in search_roots:
            if not root.is_dir():
                continue
            candidates = sorted(root.rglob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
            if candidates:
                break
        if not candidates:
            raise RuntimeError("PrismAudio demo.sh finished without producing a WAV file in the isolated run directory.")
        _copy_audio_as_wav(candidates[0], Path(args.output))


def _find_upstream_any(
    names: tuple[str, ...],
    *,
    upstream_source: str | Path | None = None,
    checkpoint: str | Path | None = None,
) -> Path:
    last_err: FileNotFoundError | None = None
    for name in names:
        try:
            return _find_upstream(name, upstream_source=upstream_source, checkpoint=checkpoint)
        except FileNotFoundError as exc:
            last_err = exc
    assert last_err is not None
    raise last_err


def _to_soundfile_array(audio) -> np.ndarray:
    """Convert a torch Tensor or numpy array to float32 shaped for soundfile.write."""
    if hasattr(audio, "detach"):
        tensor = audio.detach().cpu()
        if getattr(tensor, "is_floating_point", lambda: False)():
            arr = tensor.float().numpy()
        else:
            arr = tensor.numpy()
        if np.issubdtype(arr.dtype, np.integer):
            scale = float(np.iinfo(arr.dtype).max) or 1.0
            arr = arr.astype(np.float32) / scale
        else:
            arr = arr.astype(np.float32)
    else:
        arr = np.asarray(audio)
        if np.issubdtype(arr.dtype, np.integer):
            scale = float(np.iinfo(arr.dtype).max) or 1.0
            arr = arr.astype(np.float32) / scale
        else:
            arr = arr.astype(np.float32)
    arr = np.squeeze(arr)
    if arr.ndim == 2 and arr.shape[0] <= 4 and arr.shape[1] > arr.shape[0]:
        arr = arr.T
    return arr


def _write_wav(path: Path | str, audio, sample_rate: int) -> None:
    arr = _to_soundfile_array(audio)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), arr, int(sample_rate))


_AUDIO_OMNI_LOW_VRAM_THRESHOLD_BYTES = 28 * 1024**3


def _cuda_device_vram_and_capability(torch_mod, device: str) -> tuple[int | None, tuple[int, int] | None]:
    """Return ``(total_memory_bytes, (major, minor))`` for a CUDA device if available."""
    dev = torch_mod.device(device)
    if dev.type != "cuda":
        return None, None
    cuda = getattr(torch_mod, "cuda", None)
    if cuda is None:
        return None, None
    if dev.index is not None:
        idx = dev.index
    else:
        try:
            idx = int(cuda.current_device())
        except Exception:
            idx = 0
    total_bytes: int | None = None
    cap: tuple[int, int] | None = None
    try:
        props = cuda.get_device_properties(idx)
        total_bytes = int(getattr(props, "total_memory", 0)) or None
        major = getattr(props, "major", None)
        minor = getattr(props, "minor", None)
        if major is not None and minor is not None:
            cap = (int(major), int(minor))
    except Exception:
        pass
    if cap is None:
        try:
            major, minor = cuda.get_device_capability(idx)
            cap = (int(major), int(minor))
        except Exception:
            pass
    return total_bytes, cap


def _preferred_low_precision_dtype(torch_mod, cap: tuple[int, int] | None):
    """Select bf16 on Ampere+ (sm_80+) and fp16 on Turing/older (e.g. T4 sm_75)."""
    if cap is not None:
        return torch_mod.bfloat16 if cap[0] >= 8 else torch_mod.float16
    cuda = getattr(torch_mod, "cuda", None)
    is_bf16 = getattr(cuda, "is_bf16_supported", None)
    if callable(is_bf16):
        try:
            if is_bf16():
                return torch_mod.bfloat16
        except Exception:
            pass
    return torch_mod.float16


def _resolve_audio_omni_dtype(torch_mod, device: str, requested: str | None = None):
    """Resolve optional low-precision cast dtype for Audio-Omni.

    Returns ``None`` to preserve upstream native fp32 on CPU and high-VRAM GPUs
    (>28 GiB such as A100-40GB / G4-96GB / RTX 5090), or ``torch.bfloat16`` /
    ``torch.float16`` on <=28 GiB CUDA GPUs (e.g. L4 24 GB, T4 16 GB) or when
    explicitly requested via ``--dtype`` / ``ARRIETTY_AUDIO_OMNI_DTYPE``.
    """
    raw = (requested or "").strip().lower()
    if not raw or raw == "auto":
        env_raw = os.environ.get("ARRIETTY_AUDIO_OMNI_DTYPE", "").strip().lower()
        raw = env_raw or "auto"

    if raw in {"float32", "fp32"}:
        return None
    dev = torch_mod.device(device)
    total_bytes, cap = _cuda_device_vram_and_capability(torch_mod, device)
    if raw in {"bfloat16", "bf16"}:
        if dev.type == "cuda" and cap is not None and cap[0] < 8:
            return torch_mod.float16
        return torch_mod.bfloat16
    if raw in {"float16", "fp16"}:
        return torch_mod.float16
    if raw != "auto":
        raise ValueError(f"Unsupported Audio-Omni dtype: {raw!r}")

    if dev.type != "cuda":
        return None
    if total_bytes is not None and total_bytes <= _AUDIO_OMNI_LOW_VRAM_THRESHOLD_BYTES:
        return _preferred_low_precision_dtype(torch_mod, cap)
    return None


def _is_cuda_oom(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    if "outofmemory" in name:
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


def _apply_audio_omni_low_precision(model, target_device: str, target_dtype, torch_mod) -> None:
    """Move a CPU-loaded AudioOmni wrapper to CUDA in ``target_dtype`` safely.

    Selectively casts only the heavy DiT backbone and 3B Qwen2.5-Omni thinker
    to ``target_dtype`` (~11-12 GB total) without ever rounding the Oobleck VAE
    (``pretransform``) or fp32-sensitive auxiliary conditioners (``sync_feature``,
    ``speech_prompt``, ``audio_input_prompt``) through low precision.
    """
    dev = torch_mod.device(target_device)
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "to"):
        has_structured_children = callable(getattr(inner, "named_children", None)) and (
            hasattr(inner, "pretransform") or hasattr(inner, "conditioner")
        )
        if has_structured_children:
            for child_name, child_mod in inner.named_children():
                if child_name == "pretransform":
                    if hasattr(child_mod, "to"):
                        child_mod.to(device=dev)
                elif child_name == "conditioner":
                    cond_map = getattr(child_mod, "conditioners", None)
                    if isinstance(cond_map, dict) or hasattr(cond_map, "items"):
                        for cond_key, cond_mod in cond_map.items():
                            if not hasattr(cond_mod, "to"):
                                continue
                            if cond_key == "omni_prompt":
                                cond_mod.to(device=dev, dtype=target_dtype)
                            else:
                                cond_mod.to(device=dev)
                        if callable(getattr(child_mod, "named_children", None)):
                            for sub_name, sub_mod in child_mod.named_children():
                                if sub_name != "conditioners" and hasattr(sub_mod, "to"):
                                    sub_mod.to(device=dev)
                    elif hasattr(child_mod, "to"):
                        child_mod.to(device=dev)
                elif hasattr(child_mod, "to"):
                    child_mod.to(device=dev, dtype=target_dtype)
            # Move any direct (non-child) parameters/buffers on inner to target device.
            if callable(getattr(inner, "named_parameters", None)):
                for p_name, param in inner.named_parameters(recurse=False):
                    if param is not None and param.device != dev:
                        inner.register_parameter(p_name, torch_mod.nn.Parameter(param.data.to(device=dev), requires_grad=param.requires_grad))
            if callable(getattr(inner, "named_buffers", None)):
                for b_name, buf in inner.named_buffers(recurse=False):
                    if buf is not None and buf.device != dev:
                        inner.register_buffer(b_name, buf.to(device=dev))
        else:
            inner = inner.to(device=dev, dtype=target_dtype)
        if hasattr(inner, "eval") and callable(inner.eval):
            inner = inner.eval()
        model.model = inner
    elif hasattr(model, "to"):
        model.to(device=dev, dtype=target_dtype)
    model.device = dev


def _load_audio_omni_model(
    audio_omni_cls,
    *,
    config_path: Path,
    ckpt_path: Path,
    device: str,
    target_dtype,
    torch_mod,
    repo: Path,
    allow_oom_fallback: bool = True,
):
    """Instantiate AudioOmni with optional CPU-staged low-precision casting and OOM fallback."""
    config_abs = str(config_path.resolve())
    ckpt_abs = str(ckpt_path.resolve())
    need_chdir = (repo / "audio_omni" / "data" / "vocab.txt").is_file()

    def _construct(init_device: str):
        if not need_chdir:
            return audio_omni_cls(config_path=config_abs, ckpt_path=ckpt_abs, device=init_device)
        prev_cwd = os.getcwd()
        os.chdir(str(repo))
        try:
            return audio_omni_cls(config_path=config_abs, ckpt_path=ckpt_abs, device=init_device)
        finally:
            os.chdir(prev_cwd)

    if target_dtype is not None:
        model = _construct("cpu")
        _apply_audio_omni_low_precision(model, device, target_dtype, torch_mod)
        return model, target_dtype

    oom_hit = False
    try:
        return _construct(str(device)), None
    except RuntimeError as exc:
        if not allow_oom_fallback or torch_mod.device(device).type != "cuda" or not _is_cuda_oom(exc):
            raise
        oom_hit = True

    if oom_hit:
        # Execute cleanup and retry outside the except block so the exception
        # traceback cannot pin failed model allocations in VRAM.
        gc.collect()
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None and hasattr(cuda, "empty_cache"):
            try:
                cuda.empty_cache()
            except Exception:
                pass
        _, cap = _cuda_device_vram_and_capability(torch_mod, device)
        fallback_dtype = _preferred_low_precision_dtype(torch_mod, cap)
        print(
            f"Warning: audio_omni hit CUDA OOM in native fp32; retrying via CPU-staged {fallback_dtype}.",
            file=sys.stderr,
        )
        model = _construct("cpu")
        _apply_audio_omni_low_precision(model, device, fallback_dtype, torch_mod)
        return model, fallback_dtype
    raise AssertionError("unreachable")


def run_audio_omni(args: argparse.Namespace) -> None:
    import torch

    video_exts = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
    audio_exts = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
    src = Path(args.input).resolve() if args.input else None
    if src is not None:
        if not src.is_file():
            raise FileNotFoundError(f"Audio-Omni input file not found: {src}")
        if src.suffix.lower() not in (video_exts | audio_exts):
            supported = ", ".join(sorted(video_exts | audio_exts))
            raise ValueError(
                f"Unsupported Audio-Omni input format {src.suffix!r} for {src}; supported: {supported}"
            )

    repo = _find_upstream_any(
        ("Audio-Omni", "audio-omni"),
        upstream_source=args.upstream_source,
        checkpoint=args.checkpoint,
    ).resolve()
    sys.path.insert(0, str(repo))
    from audio_omni.api import AudioOmni

    ckpt = Path(args.checkpoint)
    ckpt_dir = ckpt if ckpt.is_dir() else ckpt.parent
    ckpt_path = ckpt if ckpt.is_file() else (ckpt_dir / "model.ckpt")
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Audio-Omni checkpoint model.ckpt not found at {ckpt_path}")

    config_candidates = (
        ckpt_dir / "Audio-Omni.json",
        ckpt_dir / "model_config.json",
        repo / "model" / "Audio-Omni.json",
    )
    config_path = next((p for p in config_candidates if p.is_file()), None)
    if config_path is None:
        raise FileNotFoundError(
            f"Audio-Omni.json config not found; checked {[str(p) for p in config_candidates]}"
        )

    synchformer = ckpt_dir / "synchformer_state_dict.pth"
    if synchformer.is_file():
        os.environ.setdefault("SYNCHFORMER_CKPT", str(synchformer.resolve()))

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    requested_dtype = (getattr(args, "dtype", "auto") or "auto").strip().lower()
    env_dtype = os.environ.get("ARRIETTY_AUDIO_OMNI_DTYPE", "").strip().lower()
    effective_request = env_dtype if requested_dtype in {"", "auto"} and env_dtype else requested_dtype
    target_dtype = _resolve_audio_omni_dtype(torch, str(device), requested_dtype)
    model, active_dtype = _load_audio_omni_model(
        AudioOmni,
        config_path=config_path,
        ckpt_path=ckpt_path,
        device=str(device),
        target_dtype=target_dtype,
        torch_mod=torch,
        repo=repo,
        allow_oom_fallback=effective_request not in {"float32", "fp32"},
    )
    backbone = _extract_torch_module(getattr(model, "model", model), ("model", "transformer", "dit"))
    prompt = (args.prompt or "Warm atmospheric acoustic music with tight percussion").strip()
    seed = int(args.seed)
    out_path = Path(args.output).resolve()

    use_cuda_amp = (
        active_dtype is not None
        and torch.device(device).type == "cuda"
        and bool(torch.cuda.is_available())
    )
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=active_dtype)
        if use_cuda_amp
        else contextlib.nullcontext()
    )

    with _optimize_context(backbone, args, str(device)), torch.inference_mode(), amp_ctx:
        if src is not None and src.suffix.lower() in video_exts:
            output = model.generate(
                "V2A",
                prompt=prompt,
                video_path=str(src),
                steps=50,
                cfg_scale=7.0,
                seconds_total=10,
                seed=seed,
            )
        elif src is not None and src.suffix.lower() in audio_exts:
            lower = prompt.lower()
            edit_desc = prompt
            if lower.startswith("remove "):
                edit_task = "Remove"
                edit_desc = prompt[len("remove ") :].strip() or prompt
            elif lower.startswith("extract "):
                edit_task = "Extract"
                edit_desc = prompt[len("extract ") :].strip() or prompt
            else:
                edit_task = "Add"
                if lower.startswith("add "):
                    edit_desc = prompt[len("add ") :].strip() or prompt
            output = model.edit(
                edit_task,
                str(src),
                desc=edit_desc,
                steps=50,
                cfg_scale=7.0,
                seed=seed,
            )
        else:
            output = model.generate(
                "T2M",
                prompt=prompt,
                steps=50,
                cfg_scale=7.0,
                seconds_total=10,
                seed=seed,
            )
    _write_wav(out_path, output, int(getattr(model, "sample_rate", 44100)))


def apply_open_qwen_music_steering(model: Any, slots: Any = None, *, orthogonalize: bool = True) -> Any:
    """Attach MusicRFM SteeringHookSession for Open-Qwen-Music (from slots or ARRIETTY_STEERING_SLOTS_JSON)."""
    from arrietty.training.activation_steering import parse_steering_slots_json, steering_session_or_noop

    active_slots = slots
    if active_slots is None:
        active_slots = parse_steering_slots_json(os.environ.get("ARRIETTY_STEERING_SLOTS_JSON", ""))
    return steering_session_or_noop(model, active_slots, backend_id="open_qwen_music", orthogonalize=orthogonalize)


def _open_qwen_music_launch_script() -> str:
    return (
        "import dataclasses, gc, os, runpy, sys\n"
        "def _install_nyquist_trim():\n"
        "    quant_mode = os.environ.get('ARRIETTY_OQM_QUANT_MODE', 'none')\n"
        "    phase_offload = os.environ.get('ARRIETTY_OQM_PHASE_OFFLOAD', 'none')\n"
        "    fail_unsup = os.environ.get('ARRIETTY_OQM_ALLOW_UNSUPPORTED_QUANT', '0') != '1'\n"
        "    needs_opt = (quant_mode != 'none') or (phase_offload != 'none')\n"
        "    try:\n"
        "        import torch\n"
        "        from open_qwen_music.render import inference as inf\n"
        "    except ImportError as exc:\n"
        "        if needs_opt and fail_unsup:\n"
        "            raise RuntimeError(f'Open-Qwen-Music optimization hook could not import inference module: {exc}') from exc\n"
        "        return\n"
        "    cls = next((v for v in vars(inf).values() if isinstance(v, type) and hasattr(v, '_refine')), None)\n"
        "    if cls is None:\n"
        "        if needs_opt and fail_unsup:\n"
        "            raise RuntimeError('Open-Qwen-Music optimization hook could not locate inference renderer class (_refine)')\n"
        "        return\n"
        "    if quant_mode != 'none':\n"
        "        if not hasattr(cls, '__init__'):\n"
        "            if fail_unsup:\n"
        "                raise RuntimeError(f'Open-Qwen-Music renderer class missing __init__ for {quant_mode} quantization')\n"
        "        else:\n"
        "            orig_init = cls.__init__\n"
        "            def _patched_init(self, *a, **kw):\n"
        "                orig_init(self, *a, **kw)\n"
        "                from arrietty.training.frozen_quantization import quantize_frozen_linears_with_policy\n"
        "                quantized_total = 0\n"
        "                for attr in vars(self).values():\n"
        "                    if isinstance(attr, torch.nn.Module):\n"
        "                        attr.requires_grad_(False)\n"
        "                        dev = next((p.device for p in attr.parameters()), torch.device('cpu'))\n"
        "                        res = quantize_frozen_linears_with_policy(\n"
        "                            attr, mode=quant_mode, frozen_only=True, fail_if_unsupported=fail_unsup,\n"
        "                            device=dev, log_event=lambda *_e: None,\n"
        "                        )\n"
        "                        if isinstance(res, int) and not isinstance(res, bool):\n"
        "                            quantized_total += res\n"
        "                        elif isinstance(res, dict):\n"
        "                            quantized_total += int(res.get('quantized_modules', 0) or 0)\n"
        "                        else:\n"
        "                            quantized_total += int(getattr(res, 'quantized_modules', 0) or 0)\n"
        "                if quantized_total <= 0:\n"
        "                    msg = f'Open-Qwen-Music {quant_mode} quantization matched 0 frozen Linear modules'\n"
        "                    if fail_unsup:\n"
        "                        raise RuntimeError(msg)\n"
        "                    print(f'[warning] {msg}', flush=True)\n"
        "            cls.__init__ = _patched_init\n"
        "    orig_refine = cls._refine\n"
        "    def _patched_refine(self, spectrum, use_refiner=True):\n"
        "        if phase_offload == 'cpu':\n"
        "            for name, attr in list(vars(self).items()):\n"
        "                if name != 'refiner' and isinstance(attr, torch.nn.Module):\n"
        "                    attr.to('cpu')\n"
        "            gc.collect()\n"
        "            if torch.cuda.is_available():\n"
        "                torch.cuda.empty_cache()\n"
        "        if not use_refiner or getattr(self, 'refiner', None) is None:\n"
        "            return orig_refine(self, spectrum, use_refiner=False)\n"
        "        ref = getattr(self.refiner, 'refine', self.refiner)\n"
        "        base = spectrum.spectrum if hasattr(spectrum, 'spectrum') else spectrum\n"
        "        out = ref(base)\n"
        "        out_t = out.spectrum if hasattr(out, 'spectrum') else out\n"
        "        if (\n"
        "            isinstance(out_t, torch.Tensor)\n"
        "            and isinstance(base, torch.Tensor)\n"
        "            and out_t.ndim == 4\n"
        "            and base.ndim == 4\n"
        "            and base.shape[-2] == 480\n"
        "            and out_t.shape[-2] == 481\n"
        "        ):\n"
        "            out_t = out_t[..., :480, :]\n"
        "        if hasattr(inf, 'STFTOutput') and isinstance(spectrum, inf.STFTOutput):\n"
        "            if dataclasses.is_dataclass(spectrum) and not isinstance(spectrum, type):\n"
        "                return dataclasses.replace(spectrum, spectrum=out_t)\n"
        "            return inf.STFTOutput(\n"
        "                spectrum=out_t,\n"
        "                audio_lengths=spectrum.audio_lengths,\n"
        "                spectrum_lengths=spectrum.spectrum_lengths,\n"
        "                spectrum_mask=spectrum.spectrum_mask,\n"
        "                waveform_dtype=spectrum.waveform_dtype,\n"
        "            )\n"
        "        return out_t\n"
        "    cls._refine = _patched_refine\n"
        "    steering_json = os.environ.get('ARRIETTY_STEERING_SLOTS_JSON', '').strip()\n"
        "    if steering_json:\n"
        "        from arrietty.training.native_runner import apply_open_qwen_music_steering\n"
        "        orig_init_steer = cls.__init__\n"
        "        def _steered_init(self, *a, **kw):\n"
        "            orig_init_steer(self, *a, **kw)\n"
        "            self._arrietty_steering_sessions = []\n"
        "            for attr in vars(self).values():\n"
        "                if isinstance(attr, torch.nn.Module):\n"
        "                    try:\n"
        "                        sess = apply_open_qwen_music_steering(attr)\n"
        "                        sess.__enter__()\n"
        "                        self._arrietty_steering_sessions.append(sess)\n"
        "                    except Exception:\n"
        "                        pass\n"
        "        cls.__init__ = _steered_init\n"
        "_install_nyquist_trim()\n"
        "target = sys.argv.pop(1)\n"
        "sys.argv[0] = target\n"
        "runpy.run_path(target, run_name='__main__')\n"
    )


def run_open_qwen_music(args: argparse.Namespace) -> None:
    swap_requested = (
        int(getattr(args, "block_swap_count", 0) or 0) > 0
        or int(getattr(args, "block_swap_resident_blocks", -1)) >= 0
        or float(getattr(args, "block_swap_resident_fraction", 1.0)) < 1.0
    )
    if swap_requested and not bool(getattr(args, "allow_unsupported_block_swap", False)):
        raise ValueError(
            "Open-Qwen-Music does not support transformer block swapping in scripts/infer.py subprocess mode."
        )
    quant_mode = str(getattr(args, "quantization_mode", "none") or "none")
    phase_offload = str(getattr(args, "phase_offload_mode", "none") or "none")
    repo = _find_upstream_any(
        ("Open-Qwen-Music", "open-qwen-music"),
        upstream_source=args.upstream_source,
        checkpoint=args.checkpoint,
    ).resolve()
    infer_script = repo / "scripts" / "infer.py"
    if not infer_script.is_file():
        raise FileNotFoundError(
            f"Open-Qwen-Music official entrypoint scripts/infer.py not found under {repo}"
        )
    cfg_path = repo / "configs" / "inference" / "pipeline.yaml"
    ckpt = Path(args.checkpoint).resolve()
    ckpt_dir = ckpt if ckpt.is_dir() else ckpt.parent
    text_encoder = os.environ.get("OPEN_QWEN_MUSIC_TEXT_ENCODER", "").strip()
    if text_encoder:
        te_path = Path(text_encoder)
        if te_path.exists():
            text_encoder = str(te_path.resolve())
    if not text_encoder:
        for cand in (ckpt_dir / "text_encoder", ckpt_dir / "Qwen3-Embedding-0.6B"):
            if cand.is_dir():
                text_encoder = str(cand.resolve())
                break

    prompt = (args.prompt or "Upbeat indie pop chorus with bright guitars").strip()
    lyrics = (args.lyrics or "").strip()
    sample = {
        "sample_id": "arrietty-001",
        "description": prompt,
        "tags": {"genre": [], "mood": [], "instruments": []},
        "language": "en",
        "is_instrumental": not bool(lyrics),
        "sections": [{"label": "verse", "lyrics": lyrics, "start_sec": 0.0, "end_sec": 30.0}],
    }
    arrietty_src = Path(__file__).resolve().parents[2]
    env = {
        **os.environ,
        "PYTHONPATH": _pythonpath_with(repo / "src", repo, arrietty_src),
        "ARRIETTY_OQM_QUANT_MODE": quant_mode,
        "ARRIETTY_OQM_PHASE_OFFLOAD": phase_offload,
        "ARRIETTY_OQM_ALLOW_UNSUPPORTED_QUANT": "1" if bool(getattr(args, "allow_unsupported_quantization", False)) else "0",
    }
    steering_json = str(getattr(args, "steering_slots_json", "") or os.environ.get("ARRIETTY_STEERING_SLOTS_JSON", "")).strip()
    if steering_json:
        env["ARRIETTY_STEERING_SLOTS_JSON"] = steering_json
    with tempfile.TemporaryDirectory(prefix="arrietty-oqm-") as tmp_dir:
        tmp = Path(tmp_dir)
        prompts_jsonl = tmp / "prompts.jsonl"
        out_dir = tmp / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        prompts_jsonl.write_text(json.dumps(sample, ensure_ascii=False) + "\n", encoding="utf-8")
        # Upstream Open-Qwen-Music bandwidth-refiner can emit 481 frequency bins for a 480-bin
        # base STFT (off-by-one Nyquist bin), causing downstream attenuation if unpatched.
        # Wrap scripts/infer.py in-process to trim the extra bin and apply frozen quantization / phase CPU offload.
        launch_script = tmp / "oqm_launch.py"
        launch_script.write_text(_open_qwen_music_launch_script(), encoding="utf-8")
        cmd = [
            sys.executable,
            str(launch_script),
            str(infer_script),
            "--prompts",
            str(prompts_jsonl),
            "--output-dir",
            str(out_dir),
            "--model",
            str(ckpt),
            "--seed",
            str(int(args.seed)),
        ]
        if cfg_path.is_file():
            cmd.extend(["--config", str(cfg_path)])
        if text_encoder:
            cmd.extend(["--text-encoder", text_encoder])
        if args.device:
            cmd.extend(["--device", str(args.device)])
        _run_subprocess(cmd, cwd=repo, env=env)
        candidates = sorted(
            (p for p in out_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".wav", ".flac", ".mp3"}),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            raise RuntimeError("Open-Qwen-Music scripts/infer.py finished without producing an audio file.")
        _copy_audio_as_wav(candidates[0], Path(args.output))


def run_musicgen_stem(args: argparse.Namespace) -> None:
    import torch

    generation_duration = 15.0
    src = Path(args.input).resolve() if args.input else None
    mix_data: np.ndarray | None = None
    mix_sr = 0
    if src is not None:
        if not src.is_file():
            raise FileNotFoundError(f"MusicGen-Stem conditioning input file not found: {src}")
        try:
            mix_data, mix_sr = sf.read(str(src), dtype="float32", always_2d=True)
        except (sf.SoundFileError, RuntimeError) as exc:
            raise ValueError(
                f"Unsupported or unreadable MusicGen-Stem conditioning audio {src}: {exc}"
            ) from exc
        if mix_sr <= 0 or mix_data.shape[0] == 0:
            raise ValueError(f"MusicGen-Stem conditioning audio is empty: {src}")
        cond_duration = mix_data.shape[0] / float(mix_sr)
        if cond_duration >= generation_duration:
            raise ValueError(
                f"MusicGen-Stem conditioning audio ({cond_duration:.2f}s) must be shorter than "
                f"generation duration ({generation_duration:.1f}s) to leave room for continuation."
            )

    _install_xformers_sdpa_shim()
    repo = _find_upstream_any(
        ("audiocraft", "AudioCraft", "MusicGen-Stem"),
        upstream_source=args.upstream_source,
        checkpoint=args.checkpoint,
    ).resolve()
    sys.path.insert(0, str(repo))
    from audiocraft.models.encodec import MultiStemCompressionModel
    from audiocraft.models.loaders import load_compression_model, load_lm_model
    from audiocraft.models.musicgenstem import MusicGenStem

    raw_ckpt = str(args.checkpoint).strip()
    remote_ids = {"facebook/musicgen-stem-6cb", "facebook/musicgen-stem-7cb"}
    ckpt = Path(raw_ckpt)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    required_files = (
        "state_dict.bin",
        "compression_state_dict_bass.bin",
        "compression_state_dict_drums.bin",
        "compression_state_dict_other.bin",
    )
    if ckpt.exists():
        ckpt_dir = ckpt if ckpt.is_dir() else ckpt.parent
        variant = (args.variant or ckpt_dir.name).lower()
        canonical_name = "facebook/musicgen-stem-7cb" if "7cb" in variant else "facebook/musicgen-stem-6cb"
        missing_local = [name for name in required_files if not (ckpt_dir / name).is_file()]
        if missing_local:
            raise FileNotFoundError(
                f"Incomplete local MusicGen-Stem checkpoint directory {ckpt_dir}; "
                f"missing: {', '.join(missing_local)}"
            )
        source_id = str(ckpt_dir.resolve())
        lm = load_lm_model(source_id, device=device)
        sources = ["bass", "drums", "other"]
        compression_models = [
            load_compression_model(
                file_or_url_or_id=source_id,
                device=device,
                filename=f"compression_state_dict_{stem}.bin",
            )
            for stem in sources
        ]
        compression_model = MultiStemCompressionModel(sources, compression_models)
        model = MusicGenStem(canonical_name, compression_model, lm)
    elif raw_ckpt in remote_ids:
        model = MusicGenStem.get_pretrained(raw_ckpt, device=device)
    else:
        raise FileNotFoundError(
            f"MusicGen-Stem local checkpoint path not found: {ckpt} "
            f"(pass a local directory containing {', '.join(required_files)})"
        )

    model.set_generation_params(duration=generation_duration, cfg_coef=3.0, top_k=250, temperature=1.0)
    torch.manual_seed(int(args.seed))
    prompt = (args.prompt or "Warm bassline groove under tight acoustic drums").strip()
    backbone = _extract_torch_module(model, ("lm",))

    with _optimize_context(backbone, args, str(device)), torch.inference_mode():
        if src is not None and mix_data is not None:
            mix_tensor = torch.from_numpy(mix_data.T)
            out = model.generate_continuation_from_mixture(
                mix_tensor,
                int(mix_sr),
                descriptions=[prompt],
                progress=False,
            )
        else:
            out = model.generate([prompt], progress=False)

    sr = int(getattr(model, "sample_rate", 32000))
    out_path = Path(args.output)
    if isinstance(out, dict):
        arrays: list[np.ndarray] = []
        for stem_name, stem_tensor in out.items():
            stem_arr = _to_soundfile_array(stem_tensor[0] if getattr(stem_tensor, "ndim", 0) >= 3 else stem_tensor)
            stem_file = out_path.with_name(f"{out_path.stem}_{stem_name}.wav")
            _write_wav(stem_file, stem_arr, sr)
            arrays.append(stem_arr)
        if not arrays:
            raise RuntimeError("MusicGen-Stem returned an empty stems dictionary.")
        min_len = min(arr.shape[0] for arr in arrays)
        mix = sum(arr[:min_len] for arr in arrays)
        peak = float(np.max(np.abs(mix))) if mix.size else 0.0
        if peak > 1.0:
            mix = mix / peak
        _write_wav(out_path, mix, sr)
    else:
        item = out[0] if getattr(out, "ndim", 0) >= 3 else out
        _write_wav(out_path, item, sr)


def run_stage(args: argparse.Namespace) -> None:
    import torch

    os.environ["MPLBACKEND"] = "Agg"

    audio_exts = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac", ".opus", ".aif", ".aiff"}
    src = Path(args.input).resolve() if args.input else None
    if src is not None:
        if not src.is_file():
            raise FileNotFoundError(f"STAGE conditioning input file not found: {src}")
        if src.suffix.lower() not in audio_exts:
            supported = ", ".join(sorted(audio_exts))
            raise ValueError(
                f"Unsupported STAGE conditioning audio format {src.suffix!r} for {src}; supported: {supported}"
            )

    repo = _find_upstream_any(
        ("stage", "STAGE"),
        upstream_source=args.upstream_source,
        checkpoint=args.checkpoint,
    ).resolve()
    src_root = repo / "src"
    if src_root.is_dir():
        sys.path.insert(0, str(src_root))
    sys.path.insert(0, str(repo))
    from stage.loader import load_model
    from stage.utils.audio import load_audio, save_audio

    ckpt = Path(args.checkpoint)
    if ckpt.is_dir():
        candidates = sorted(ckpt.glob("stage-*.safetensors")) or sorted(ckpt.glob("*.safetensors"))
        if not candidates:
            raise FileNotFoundError(f"No .safetensors checkpoint found under STAGE directory {ckpt}")
        ckpt_path = candidates[0]
    else:
        ckpt_path = ckpt
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"STAGE checkpoint not found at {ckpt_path}")

    context_cpu = None
    if src is not None:
        try:
            context_cpu = load_audio(src, sample_rate=32000, stereo=False)
        except Exception as exc:
            raise ValueError(
                f"Unsupported or unreadable STAGE conditioning audio {src}: {exc}"
            ) from exc

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(ckpt_path, device=str(device))
    backbone = _extract_torch_module(model, ("lm", "model", "transformer"))
    torch.manual_seed(int(args.seed))
    prompt = (args.prompt or "Syncopated electric guitar accompaniment over the mix").strip()

    context = context_cpu.to(model.device) if context_cpu is not None else None

    with _optimize_context(backbone, args, str(device)), torch.inference_mode():
        out = model.generate(
            n_samples=1,
            gen_seconds=10,
            prompt=None,
            context=context,
            style=None,
            beat=None,
            description=[prompt] if prompt else None,
            prog_bar=False,
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_audio(out, out_path, sample_rate=32000)


def _resolve_torch_dtype(requested: str | None, device: str):
    """Resolve explicit or auto torch dtype, avoiding software bf16 on sm_<80 GPUs."""
    import torch

    raw = (requested or "auto").strip().lower()
    if raw in {"float32", "fp32"}:
        return torch.float32
    dev = torch.device(device)
    _, cap = _cuda_device_vram_and_capability(torch, str(dev))
    if raw in {"bfloat16", "bf16"}:
        if dev.type == "cuda" and cap is not None and cap[0] < 8:
            return torch.float16
        return torch.bfloat16
    if raw in {"float16", "fp16"}:
        return torch.float16
    if raw != "auto":
        raise ValueError(f"Unsupported torch dtype: {raw!r}")
    if dev.type == "cuda" and torch.cuda.is_available():
        return _preferred_low_precision_dtype(torch, cap)
    return torch.float32


def run_qwen3_tts(args: argparse.Namespace) -> None:
    import torch
    from qwen_tts import Qwen3TTSModel

    ckpt = Path(args.checkpoint).resolve()
    device = str(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    dtype = _resolve_torch_dtype(args.dtype, device)
    model = Qwen3TTSModel.from_pretrained(str(ckpt), device_map=device, dtype=dtype)
    text = (args.lyrics or args.prompt or "Arrietty Studio voice synthesis check.").strip()
    instruct = (args.prompt or "Warm, expressive studio vocalist.").strip()
    ref_audio = (getattr(args, "reference_audio", "") or args.input or "").strip()
    variant = (args.variant or "").lower()
    if ref_audio:
        wavs, sr = model.generate_voice_clone(
            text=text,
            language="English",
            ref_audio=str(Path(ref_audio).resolve()),
            ref_text=instruct,
        )
    elif "voice_design" in variant or hasattr(model, "generate_voice_design"):
        wavs, sr = model.generate_voice_design(text=text, language="English", instruct=instruct)
    else:
        wavs, sr = model.generate_custom_voice(text=text, language="English", speaker="Vivian")
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), np.asarray(wavs[0], dtype=np.float32), int(sr))


def run_voxcpm2(args: argparse.Namespace) -> None:
    from voxcpm import VoxCPM

    ckpt = Path(args.checkpoint).resolve()
    model = VoxCPM.from_pretrained(str(ckpt))
    text = (args.lyrics or args.prompt or "Arrietty Studio native 48 kHz voice synthesis.").strip()
    ref_audio = (getattr(args, "reference_audio", "") or args.input or "").strip()
    gen_kwargs: dict[str, Any] = {"text": text, "cfg_value": 2.0, "inference_timesteps": 10}
    if ref_audio:
        gen_kwargs["prompt_wav_path"] = str(Path(ref_audio).resolve())
        if args.prompt:
            gen_kwargs["prompt_text"] = args.prompt.strip()
    wav = model.generate(**gen_kwargs)
    sr = int(getattr(getattr(model, "tts_model", None), "sample_rate", 48000))
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), np.asarray(wav, dtype=np.float32), sr)


def run_openbeats1(args: argparse.Namespace) -> None:
    import torch
    from safetensors.torch import load_file as load_safetensors

    ckpt = Path(args.checkpoint).resolve()
    ckpt_dir = ckpt if ckpt.is_dir() else ckpt.parent
    vae_dir = ckpt_dir / "vae"
    if not vae_dir.is_dir():
        for cand in (ckpt_dir / "YuE2-Vae", ckpt_dir.parent / "yue2_vae", ckpt_dir.parent / "YuE2-Vae"):
            if cand.is_dir():
                vae_dir = cand
                break
    if not vae_dir.is_dir():
        raise FileNotFoundError(f"OpenBeats-1 requires a local YuE2-Vae directory alongside {ckpt_dir}")
    if args.upstream_source:
        sys.path.insert(0, str(Path(args.upstream_source).resolve()))
    from yue2.modeling_vae import YuE2VAE
    from yue2.modeling_yue2 import YuE2Config, YuE2ForCausalLM

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = _resolve_torch_dtype(args.dtype, str(device))
    cfg = YuE2Config.from_json_file(str(ckpt_dir / "config.json"))
    model = YuE2ForCausalLM(cfg)
    weight_file = ckpt if ckpt.is_file() else ckpt_dir / "model.safetensors"
    sd = load_safetensors(str(weight_file), device="cpu")
    model.load_state_dict(sd, strict=False)
    del sd
    model = model.to(device=device, dtype=dtype).eval()
    torch.manual_seed(int(args.seed))
    prompt_bytes = (args.prompt or "upbeat studio song").encode("utf-8")[:32]
    prompt_ids = torch.tensor(
        [[10 + (b % 490) for b in prompt_bytes] or [42] * 16], device=device, dtype=torch.long
    )
    with torch.no_grad():
        gen_ids = prompt_ids
        for _ in range(16):
            step_out = model(input_ids=gen_ids, use_cache=False)
            next_tok = torch.argmax(step_out.logits[:, -1:, :], dim=-1)
            gen_ids = torch.cat([gen_ids, next_tok], dim=1)
        n_ar = int(gen_ids.shape[1])
        t_lat = 75
        total_s = n_ar + t_lat + 2
        tokens = torch.zeros((1, total_s), device=device, dtype=torch.long)
        tokens[:, :n_ar] = gen_ids
        ar_mask = torch.zeros((1, total_s), device=device, dtype=torch.bool)
        ar_mask[:, :n_ar] = True
        nar_mask = ~ar_mask
        nar_content_mask = torch.zeros((1, total_s), device=device, dtype=torch.bool)
        nar_content_mask[:, n_ar + 1 : n_ar + 1 + t_lat] = True
        x_t = torch.randn((t_lat, int(cfg.latent_dim)), device=device, dtype=dtype)
        t_grid = torch.linspace(-4.0, 4.0, 9)
        for idx in range(8):
            t_cur = float(t_grid[idx].item())
            t_next = float(t_grid[idx + 1].item())
            t_s0 = float(model._shift_t_value(t_cur, device, torch.float32).item())
            t_s1 = float(model._shift_t_value(t_next, device, torch.float32).item())
            v_pred = model.nar_velocity(
                tokens=tokens, ar_mask=ar_mask, nar_mask=nar_mask,
                nar_content_mask=nar_content_mask, x_t=x_t, t_value=t_cur,
            )
            x_t = x_t + (t_s1 - t_s0) * v_pred
        latents = x_t.unsqueeze(0).float()
    del model
    vae = YuE2VAE.from_pretrained(str(vae_dir), decoder_only=True, device=str(device))
    with torch.no_grad():
        z_in = latents.transpose(1, 2).contiguous() if latents.shape[-1] == getattr(vae.config, "latent_dim", latents.shape[-1]) else latents.contiguous()
        audio_t = vae.decode(z_in)
        if isinstance(audio_t, tuple):
            audio_t = audio_t[0]
        audio_np = audio_t[0].detach().float().cpu().numpy()
        if audio_np.ndim == 2 and audio_np.shape[0] <= 2:
            audio_np = audio_np.T
        audio_np = np.clip(audio_np, -1.0, 1.0)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), audio_np.astype(np.float32), int(getattr(vae.config, "sample_rate", 48000)))


def _resolve_groovamusic_root(checkpoint: Path) -> Path:
    ckpt = checkpoint.resolve()
    root = ckpt if ckpt.is_dir() else ckpt.parent
    if (root / "groova").is_dir() and (root / "msvae").is_dir():
        return root
    if root.name == "groova" and (root.parent / "msvae").is_dir():
        return root.parent
    raise FileNotFoundError(
        f"GroovaMusic checkpoint directory must contain groova/ and msvae/ subdirectories: {root}"
    )


def run_groovamusic(args: argparse.Namespace) -> None:
    import gc
    import json
    import torch
    from safetensors import safe_open

    root = _resolve_groovamusic_root(Path(args.checkpoint))
    groova_dir = root / "groova"
    msvae_dir = root / "msvae"
    required = (
        groova_dir / "config.json",
        groova_dir / "model.safetensors",
        groova_dir / "tokenizer.json",
        groova_dir / "tokenizer_config.json",
        msvae_dir / "bigvgan_v2_48khz_25hz_base_vae64.json",
        msvae_dir / "model.safetensors",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"GroovaMusic checkpoint is incomplete; missing: {', '.join(missing)}")

    if args.upstream_source:
        sys.path.insert(0, str(Path(args.upstream_source).resolve()))

    from groova.codec.decoder import MsvaeDecoder
    from groova.config import GroovaConfig
    from groova.model.groova import GroovaModel
    from tokenizers import Tokenizer

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = _resolve_torch_dtype(args.dtype, str(device))
    phase_offload = str(getattr(args, "phase_offload_mode", "none") or "none").strip().lower() != "none"

    config = GroovaConfig.model_validate_json((groova_dir / "config.json").read_text(encoding="utf-8"))
    tokenizer = Tokenizer.from_file(str(groova_dir / "tokenizer.json"))
    tokenizer_config = json.loads((groova_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    special_ids = tokenizer_config["groova_special_tokens"]

    # Stream the 11.1 GiB FP32 safetensors directly into target dtype/device to stay within
    # low-RAM hosts (e.g., 12.7 GiB Colab T4) while preserving strict key completeness.
    prev_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        with torch.device(device):
            model = GroovaModel(config, tokenizer, msvae=None, special_token_ids=special_ids, device=device)
    finally:
        torch.set_default_dtype(prev_dtype)

    params_and_bufs = {**dict(model.named_parameters()), **dict(model.named_buffers())}
    expected_keys = set(model.state_dict().keys())
    loaded_keys: set[str] = set()
    with safe_open(str(groova_dir / "model.safetensors"), framework="pt", device="cpu") as weights:
        for key in weights.keys():
            if key not in expected_keys:
                raise KeyError(f"Unexpected GroovaMusic weight key: {key}")
            tensor = weights.get_tensor(key)
            target = params_and_bufs[key]
            if tuple(tensor.shape) != tuple(target.shape):
                raise RuntimeError(
                    f"Shape mismatch for GroovaMusic weight {key}: "
                    f"expected {tuple(target.shape)}, got {tuple(tensor.shape)}"
                )
            target.data.copy_(tensor.to(device=device, dtype=target.dtype))
            del tensor, target
            loaded_keys.add(key)
    del params_and_bufs
    missing_keys = sorted(expected_keys - loaded_keys)
    if missing_keys:
        raise RuntimeError(f"Missing GroovaMusic weight keys ({len(missing_keys)}): {missing_keys[:5]}")

    model.eval()
    if os.environ.get("ARRIETTY_GROOVAMUSIC_COMPILE", "").strip() == "1":
        try:
            model.feat_decoder.estimator = torch.compile(
                model.feat_decoder.estimator, mode="reduce-overhead"
            )
        except Exception:
            pass

    style_prompt = (args.prompt or "Smooth soulful R&B groove with warm electric piano and soft bassline").strip()
    lyrics = (args.lyrics or "[verse]\nSoft lights glow across the quiet midnight street").strip()
    cot = os.environ.get("ARRIETTY_GROOVAMUSIC_COT", "").strip().lower() in {"1", "true", "yes"}
    max_len = int(os.environ.get("ARRIETTY_GROOVAMUSIC_MAX_LEN", str(GroovaModel.DEFAULT_MAX_LEN)))
    min_len = min(int(os.environ.get("ARRIETTY_GROOVAMUSIC_MIN_LEN", "10")), max(0, max_len - 1))
    steps = int(os.environ.get("ARRIETTY_GROOVAMUSIC_STEPS", "40"))
    cfg_value = float(os.environ.get("ARRIETTY_GROOVAMUSIC_CFG", "1.5"))

    if phase_offload:
        class _LatentCapture:
            def __init__(self) -> None:
                self.latents = None

            def decode(self, latents: torch.Tensor) -> torch.Tensor:
                self.latents = latents.detach().cpu()
                return self.latents

        capture = _LatentCapture()
        model.msvae = capture
        with _optimize_context(model, args, str(device)):
            model.generate(
                target_lyrics=lyrics,
                natural_prompt=style_prompt,
                seed=int(args.seed),
                min_len=min_len,
                max_len=max_len,
                inference_timesteps=steps,
                cfg_value=cfg_value,
                cot=cot,
            )
        latents = capture.latents
        del capture, model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        msvae = MsvaeDecoder(msvae_dir, device)
        with torch.inference_mode():
            waveform = msvae.decode(latents.to(torch.float32)).cpu()
        del msvae
    else:
        msvae = MsvaeDecoder(msvae_dir, device)
        msvae.to(dtype).to(torch.float32)
        model.msvae = msvae
        with _optimize_context(model, args, str(device)):
            waveform = model.generate(
                target_lyrics=lyrics,
                natural_prompt=style_prompt,
                seed=int(args.seed),
                min_len=min_len,
                max_len=max_len,
                inference_timesteps=steps,
                cfg_value=cfg_value,
                cot=cot,
            )

    audio_t = waveform[0] if waveform.ndim == 3 and waveform.size(0) == 1 else waveform
    audio_np = audio_t.detach().float().cpu().numpy()
    if audio_np.ndim == 2 and audio_np.shape[0] <= 2:
        audio_np = audio_np.T
    if not audio_np.size or not np.isfinite(audio_np).all():
        raise RuntimeError("GroovaMusic generated an empty or non-finite waveform.")
    if audio_np.ndim != 2 or audio_np.shape[1] != 2:
        raise RuntimeError(
            f"GroovaMusic expected 48 kHz stereo waveform with shape (samples, 2), got {tuple(audio_np.shape)}."
        )
    sample_rate = int(MsvaeDecoder.sample_rate)
    if sample_rate != 48000:
        raise RuntimeError(f"GroovaMusic expected 48000 Hz sample rate, got {sample_rate}.")
    peak = float(np.max(np.abs(audio_np)))
    if peak > 1.0:
        audio_np = audio_np / peak
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), np.clip(audio_np, -1.0, 1.0).astype(np.float32), sample_rate)


DISPATCH = {
    "auffusion": run_auffusion,
    "mmaudio": run_mmaudio,
    "hunyuanvideo_foley": run_hunyuanvideo_foley,
    "thinksound": run_thinksound,
    "jam_0_5": run_jam_0_5,
    "make_an_audio_2": run_make_an_audio_2,
    "melodyflow": run_melodyflow,
    "so_vits_svc": run_so_vits_svc,
    "mmt": run_mmt,
    "moss_soundeffect_v2": run_moss_soundeffect_v2,
    "mimo_audio": run_mimo_audio,
    "kimi_audio": run_kimi_audio,
    "audio_omni": run_audio_omni,
    "open_qwen_music": run_open_qwen_music,
    "openbeats1": run_openbeats1,
    "groovamusic": run_groovamusic,
    "musicgen_stem": run_musicgen_stem,
    "stage": run_stage,
    "qwen3_tts": run_qwen3_tts,
    "voxcpm2": run_voxcpm2,
    "foleyworld": run_foleyworld,
    "controlfoley": run_controlfoley,
    "omniaudio_360": run_omniaudio_360,
    "vevo_1_5": run_vevo_1_5,
    "step_audio_editx": run_step_audio_editx,
    "stable_audio_open_small": run_stable_audio_open_small,
    "prismaudio": run_prismaudio,
}

SUPPORTED_BACKENDS = frozenset(DISPATCH.keys())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--variant", default="")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--lyrics", default="")
    parser.add_argument("--input", default="")
    parser.add_argument("--reference-audio", default="")
    parser.add_argument("--upstream-source", default="")
    parser.add_argument("--quantization-mode", default="none")
    parser.add_argument("--phase-offload-mode", default="none")
    parser.add_argument("--block-swap-count", type=int, default=0)
    parser.add_argument("--block-swap-resident-blocks", type=int, default=-1)
    parser.add_argument("--block-swap-resident-fraction", type=float, default=1.0)
    parser.add_argument("--allow-unsupported-quantization", action="store_true")
    parser.add_argument("--allow-unsupported-block-swap", action="store_true")
    parser.add_argument("--seed", default="42")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=("auto", "float32", "fp32", "bfloat16", "bf16", "float16", "fp16"),
    )
    parser.add_argument("--output", required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    fn = DISPATCH.get(args.backend)
    if fn is None:
        raise SystemExit(f"Unsupported native runner backend: {args.backend}")
    fn(args)


if __name__ == "__main__":
    main()
