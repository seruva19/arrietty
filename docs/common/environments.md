# Backend environments

Use Python 3.10 or 3.11 for Studio. A missing PyTorch entry in `arrietty doctor` is normal in this base environment. Check model dependencies inside the selected worker.

| Platform | Studio | Native ML backends |
| --- | --- | --- |
| Linux | Local browser | Check CUDA, drivers and backend-specific libraries |
| Windows | Local browser | Requires compatible wheels. Some upstream tools require Linux. |
| macOS | Local browser | Only compatible CPU or Metal implementations. CUDA is unavailable. |
| Colab | Notebook port proxy where supported | Depends on assigned GPU, runtime and storage |
| RunPod | Private port forwarding | Depends on pod image, GPU and driver |

ACE Music V1 Flash uses the `acemusic_flash` profile. On first online use, `uv` locates or downloads Python 3.12, installs the wheel and its extra in an isolated worker, and checks dependencies. The wheel accepts 3.12 for this worker. Other backends can still require older Python versions. To prepare it in advance, run `arrietty environments prepare --backend acemusic_flash`. Allow Git access to the pinned upstream source and check driver compatibility with CUDA 13.0.

Install the Arrietty wheel once in the base environment:

```bash
python -m pip install /path/to/arrietty-0.6.0-py3-none-any.whl
```

The repository's `environments/` directory contains dependency recipes (profiles
and constraints), not installed environments or model weights. Arrietty manages
installed environments in a separate store. Backends can require incompatible
dependency versions, so their Python environments are isolated; no manual
activation of those environments is needed. You do not need to install every
backend environment or model.

Starting training or generation online automatically prepares a missing
environment for the selected backend. The following command is optional online;
use it to prewarm the environment or prepare it before enabling model assets
offline mode:

```bash
arrietty environments prepare --backend BACKEND
```

The `prepare` command selects the backend's registered dependency profile,
installs its declared extra, checks installed dependency compatibility, and records the wheel and policy
identity. By default environments are stored under `%LOCALAPPDATA%\Arrietty\backends` (Windows) or
`$XDG_CACHE_HOME/arrietty/backends` (`~/.cache/arrietty/backends` on Linux/macOS); override the store location
with `ARRIETTY_BACKEND_ENV_ROOT` or `--root PATH`. Use `arrietty environments list` to inspect prepared environments.

Online, starting a job from the installed base application also repairs an
environment whose recorded wheel or policy identity no longer matches. Model
assets offline mode disables this network-capable preparation (controlled via
`hf_hub_offline` on **Weights & Cache Hub** or `offline_mode` on **Model Assets**,
which sets `HF_HUB_OFFLINE=1`), so prepare the backend before enabling offline mode.

Dependency profiles select compatible Python packages and official PyTorch wheel
indexes. They do not establish that every backend operation works on every host.
CUDA profiles require a compatible NVIDIA driver, and individual backend pages
describe additional operating-system or system-package requirements.

Automatic preparation checks NVIDIA compute capability with a bounded
`nvidia-smi` query, cached for the application process. On Blackwell hosts
(including RTX 50-series GPUs), the PyTorch 2.7 and 2.10 profiles use their CUDA
12.8 counterparts, preserving package versions and backend-specific constraints.
Other hosts retain the registered defaults. The query considers every GPU
reported by `nvidia-smi`, including devices masked by `CUDA_VISIBLE_DEVICES`,
because backend environments are shared across device selections. Restart the
application after changing the host's GPU hardware or driver visibility. If the
query is unavailable or cannot report compute capability, the default profile
is retained; preparation alone does not prove GPU compatibility.

The selected profile is part of the recorded environment identity. Moving an
automatic environment from an older GPU host to Blackwell causes online
preparation to replace it with the selected CUDA 12.8 environment. Moonbeam and
MLP Singer use PyTorch and Torchaudio 2.8.0 with CUDA 12.8 on detected Blackwell
hosts; their older-host defaults remain on 2.6.0. This selection does not itself
validate backend operations on a given GPU. Expert installer/configuration
overrides remain caller-owned and bypass this selection.
See PyTorch's [Blackwell support announcement](https://pytorch.org/blog/pytorch-2-7/)
and [versioned wheel instructions](https://pytorch.org/get-started/previous-versions/).

Some backends download model assets separately through asset preparation or first use.
Gated repositories can require an account with accepted terms and a local
Hugging Face login or token. Other backends require weights or source trees to be
supplied locally. Follow the selected backend page for asset locations, access
requirements, licences, and redistribution or use restrictions.

For an advanced installation with a caller-owned resolver configuration, use the
lower-level command explicitly:

```bash
arrietty environments install --backend BACKEND \
  --wheel /path/to/arrietty-0.6.0-py3-none-any.whl \
  --installer uv --config-file /path/to/uv.toml
```

This command uses the supplied configuration rather than choosing the backend's
registered automatic profile. Model weights, source checkouts, licences, and
access terms remain separate from the Python environment.

## Docker (optional)

To build and run the base interface in a container using [Dockerfile](../../Dockerfile):

```bash
docker build -t arrietty .
docker run --rm -e ARRIETTY_ALLOW_CONTAINER_BRIDGE=1 -p 127.0.0.1:8765:8765 arrietty \
  arrietty serve --host 0.0.0.0 --port 8765
```

The container runs as non-root `USER arrietty` (`uid 10001`) and defaults to container loopback (`127.0.0.1`); host loopback publishing requires opting into `ARRIETTY_ALLOW_CONTAINER_BRIDGE=1` and ensuring mounted host volumes are readable/writable by `uid 10001`. Bridge access requires Docker's `/.dockerenv` marker; Podman containers without it cannot use this command. For custom bridges, set `ARRIETTY_BRIDGE_PEERS` to a comma-separated list of trusted IP addresses to replace the detected default gateways. The image bundles `ffmpeg` (not `fluidsynth`).

## Troubleshooting

- **Python version (`3.10` / `3.11`):** Create the base virtual environment with `uv venv --python 3.11 --seed` (or `python3.11 -m venv .venv`). Python 3.12+ is not supported by several upstream audio/PyTorch wheels (except external worker setups such as `ARRIETTY_MAGENTA_RT_PYTHON` for Magenta RT).
- **`ffmpeg` missing:** Required for MP3/OGG/M4A/video decoding and transcoding. Install via `apt install ffmpeg` (Ubuntu/Debian), `brew install ffmpeg` (macOS), or `winget install Gyan.FFmpeg` (Windows), and ensure `ffmpeg` is on `PATH`.
- **`fluidsynth` missing:** Required for MIDI-to-audio rendering backends (not bundled in the Docker image). Install via `apt install fluidsynth` / `brew install fluid-synth` and supply a `.sf2` SoundFont when prompted.
- **Gated Hugging Face models (`401` / `403`):** Accept the model terms on Hugging Face and export `HF_TOKEN=hf_...` in your shell before launching `arrietty serve` or `arrietty generate`.
- **Environment & system check:** Run `arrietty doctor [--config PATH]` to inspect Python, PyTorch, CUDA/GPU detection, core ML package imports, and optional config checkpoint/vendor paths. Studio's **Run** preflight checks `HF_TOKEN` availability and VRAM heuristics before launching a job.
