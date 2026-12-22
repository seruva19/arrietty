# Changelog

All notable changes to Arrietty are documented in this file.

## [0.6.0] - 2026-12-22

Initial public preview.

### Highlights

- **Local Studio UI & CLI (`arrietty serve`, `train`, `generate`, `doctor`, `recipe`):**
  - Installs without `torch` on CPU (Python `3.10–3.11`) with 6 built-in offline themes (`moss`, `paper`, `midnight`, `dusk`, `ocean`, `ember`) and zero remote UI requests. Backend environments and Hugging Face weights are fetched on demand when you run a job.
  - Three workspaces: **`Setup`** (environment, cache, and GPU profile preflight), **`Graph`** (DAG workflow editor, docked `Model Hub`, `Node Inspector`, `Score Editor`, `Stem Mixer`, and `Batch / Map` + `If / Switch` control flow), and **`Arrange`** (multitrack timeline, Take Lanes, embedded Piano Roll, WebAudio preview, mic/WebMIDI recording, `MusicRFM` automation, sample-exact WAV/FLAC bounce, `.dawproject` / REAPER `.rpp` export, and integrated Arrange AI jobs).
- **172 registered backends & 926 workflow templates:**
  - Grouped into 6 categories and 17 subtasks: Music & Song Generation (`50`), MIDI & Symbolic Music (`36`), Analysis & Transcription (`26`), Vocals, Singing & Speech (`25`), Sound Effects & Foley (`19`), and Audio Processing & Stems (`16`).
  - Declarative manifests (`src/arrietty/manifests/`) track provenance, license categories (`Declared`, `Conditional`, `Non-commercial`, `Gated`; 68 with non-commercial terms), and isolated `uv` environment profiles (`environments/`).
  - All 172 backends pass CPU contract checks; 68 have recorded GPU runs in [gpu-verification.md](docs/common/gpu-verification.md), including 19 backends and all 7 Arrange AI modes (`Basic Pitch`, `BS-RoFormer`, and `ACE-Step 1.5` `repaint`, `cover`, `extend`, `lego_add`, `lego_extract`) verified on `v0.6.0` on an NVIDIA RTX PRO 6000 Blackwell (96 GB).
- **Shared training, low-VRAM & inference stack (`src/arrietty/training/`):**
  - Wired into 153 backends: `LoRA`, `DoRA`, `LoKr`, `LoHa`, `OFT`, `LoRA-XS`, `PiSSA`, `DOP`, `Prodigy`/`Muon`/`CAME`, `Min-SNR`, `Multi-LoRA` stacks (`Linear` / `SLERP` / `TIES` / `DARE` / orthogonal, `ComfyUI` / `Kohya` export), `Model EQ`, directional `Slider Training`, and `MusicRFM` activation steering.
  - Memory and speed controls: frozen `INT8`/`NF4` quantization, gradient checkpointing, async `TransformerBlockSwap`, encoder streaming, `StepCacheSession` (`First-Block Cache`, `TeaCache`, `TaylorSeer`), optional `torchao` FP8/NVFP4 quantization, and regional `torch.compile`.
  - Data and alignment tools: LUFS normalization, perceptual chroma deduplication, forced lyrics alignment, `FAD`/`KID` and `Reward Judge` / `Best-of-N`, plus `SimPO`, `ORPO`, `KTO`, `Flow-GRPO`, and `MixGRPO`.
- **Packaging & runtime compatibility:**
  - Complete optional dependency extras for audio/MIDI backends (`basic_pitch`, `bs_roformer`, `clearervoice`, `demucs`, `flashsr`, `mimi`, `scnet`, `apollo`, `sam_audio`, `text2midi`, `voxcpm2`), pinned `heartlib` (`torchtune==0.4.0`, `torchao==0.9.0`), and `aria` `torch>=2.3,<3`.
  - Cross-version runtime compatibility: `soundfile`-backed WAV writer (`save_audio_tensor`) avoiding `torchaudio >= 2.9` `torchcodec` issues, `transformers` 4.x/5.x `EncodecFeatureExtractor` support for `mimi`/`xcodec2`, lazy `mido` import, and `MPLBACKEND=Agg` for headless workers and notebooks.
- **Security & deployment:**
  - Loopback binding (`127.0.0.1`) by default with opt-in authenticated Docker bridge mode, Jupyter-style per-session token auth (`/?token=...` -> `HttpOnly` cookie, `Authorization: Bearer`, `X-Arrietty-Token`), strict framing/origin headers, sanitized `uv` worker subprocesses, non-root `Dockerfile`, and Google Colab demo notebook (`notebooks/arrietty_demo.ipynb`).
