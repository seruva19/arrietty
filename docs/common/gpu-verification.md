# GPU Verification (`v0.6.0`)

Every backend in Arrietty has automated CPU contract and workflow tests. This page tracks named GPU runs that actually loaded weights and produced real outputs on CUDA hardware.

As of `v0.6.0`, **68 distinct backends** have recorded GPU runs:
- **19 backends + all 7 Arrange AI modes** were freshly verified on `v0.6.0` using an **NVIDIA RTX PRO 6000 Blackwell (96 GB)** (Google Colab G4, Python 3.11 / 3.12, PyTorch `2.11.0+cu128`), plus an RTX 5090 local smoke run for Arrange AI.
- **49 additional backends** have earlier recorded runs from `v0.3–v0.5` on T4, L4, A100, and RTX 5090.
- The remaining **104 backends** have CPU contract coverage only on this page (including 2 externally blocked backends noted at the bottom).

## Fresh `v0.6.0` Blackwell G4 runs (`RTX PRO 6000 96 GB`)

All runs below executed through the `arrietty-0.6.0` wheel and CLI (`arrietty generate`) or the real `DawJobManager` + `TrainerManager` Arrange stack. VRAM values are `nvidia-smi` peak process memory during generation; they are observations, not minimum requirements.

### Arrange AI end-to-end (`7 / 7` passed)

| Mode | Backend / variant | Time | Verified output |
| --- | --- | --- | --- |
| Extract MIDI | `basic_pitch` | `0.82s` | 88 MIDI notes applied to timeline |
| Explode Stems | `bs_roformer` | `2.64s` | `vocals` + `other` stem tracks |
| Repaint | `acestep` (`turbo`) | `7.86s` | 48 kHz splice, `pre_max_diff=0.0`, `post_max_diff=0.0` |
| Cover | `acestep` (`turbo`) | `6.56s` | 48 kHz full take (`full_rms_diff=0.173`) |
| Extend | `acestep` (`base`) | `6.66s` | `+3.99s` continuation, `pre_max_diff=0.0` |
| Lego Add | `acestep` (`base`) | `6.65s` | 48 kHz region splice, `pre/post_max_diff=0.0` |
| Lego Extract | `acestep` (`base`) | `6.66s` | Isolated stem take applied to timeline |

### Backend verification (`19` distinct backends)

| Backend | Variant | Time | Peak VRAM (`nvidia-smi`) | Output |
| --- | --- | --- | --- | --- |
| [acestep](../backends/acestep/README.md) | `xl_turbo` (`turbo`/`base` in Arrange) | `82.34s` | `11,969 MiB` | Stereo WAV |
| [acemusic_flash](../backends/acemusic_flash/README.md) | `acemusic_flash_bf16` (Python 3.12) | `37.90s` | `7,183 MiB` | 48 kHz WAV (`10.0s`) |
| [aria](../backends/aria/README.md) | `medium-gen` | `28.00s` | `3,679 MiB` | MIDI + rendered WAV (`97.5s`) |
| [audio_flamingo_3](../backends/audio_flamingo_3/README.md) | `audio_flamingo_3_hf` | `16.94s` | `16,543 MiB` | Caption JSON + manifest |
| [audioldm2](../backends/audioldm2/README.md) | `audioldm2-music-665k` | `14.27s` | `3,297 MiB` | WAV |
| [auffusion](../backends/auffusion/README.md) | `auffusion_full` | `16.75s` | `4,017 MiB` | 16 kHz WAV (`10.0s`) |
| [basic_pitch](../backends/basic_pitch/README.md) | Arrange MIDI extraction | `0.82s` | — | 88 notes |
| [bs_roformer](../backends/bs_roformer/README.md) | Arrange stem split | `2.64s` | — | 2 stems (`vocals`, `other`) |
| [clearervoice](../backends/clearervoice/README.md) | `mossformer2_se_48k` | `13.46s` | `963 MiB` | 44.1 kHz WAV (`8.0s`) |
| [deformer](../backends/deformer/README.md) | `deformer_m` | `10.67s` | `68,823 MiB` | 12 separated stems |
| [demucs](../backends/demucs/README.md) | `htdemucs` | `3.13s` | `1,605 MiB` | 4 stems (`bass`, `drums`, `other`, `vocals`) |
| [diffrhythm](../backends/diffrhythm/README.md) | `diffrhythm-1_2` | `30.15s` | `7,561 MiB` | Full-song WAV |
| [flashsr](../backends/flashsr/README.md) | `flashsr_48k` | `19.11s` | `5,515 MiB` | 48 kHz upsampled WAV (`8.0s`) |
| [mimi](../backends/mimi/README.md) | `mimi_24k_8q` | `3.90s` | `1,283 MiB` | 24 kHz roundtrip WAV |
| [musicgen](../backends/musicgen/README.md) | `musicgen-small` | `10.34s` | `3,667 MiB` | WAV |
| [notagen](../backends/notagen/README.md) | `notagen-x` | `39.00s` | `2,955 MiB` | Symbolic ABC / MIDI |
| [songformer](../backends/songformer/README.md) | `songformer` | `1.37s` | — | Structure segmentation JSON |
| [tangoflux](../backends/tangoflux/README.md) | `tangoflux` | `20.19s` | `11,633 MiB` | 44.1 kHz WAV |
| [xcodec2](../backends/xcodec2/README.md) | `xcodec2_16k_50hz` | `11.96s` | `3,475 MiB` | 16 kHz roundtrip WAV |

## Earlier per-backend PyTorch allocator measurements (`v0.3–v0.5`)

These 22 backend pages carry detailed PyTorch allocated-memory tables (73 observations total, excluding reserved cache). Follow each link for precision, variant, and mode details.

| Backend | GPU | Operation | Allocated peaks (MiB) |
| --- | --- | --- | --- |
| [audio_flamingo_3](../backends/audio_flamingo_3/README.md) | A100-SXM4-40GB | generate | 15824.9, 9159.7, 5812.2 |
| [audio_omni](../backends/audio_omni/README.md) | L4 | edit, generate | 18368.1, 18368.1 |
| [auffusion](../backends/auffusion/README.md) | T4 | generate | 2707.3, 2448.4, 2316.9, 2133.9 |
| [bs_roformer](../backends/bs_roformer/README.md) | T4 | generate | 950.3, 515.5, 411.1 |
| [clearervoice](../backends/clearervoice/README.md) | T4 | generate, train | 247.8, 212.4, 234.8, 456.0 |
| [deformer](../backends/deformer/README.md) | A100-SXM4-40GB | generate | 24932.4, 25751.6, 25387.0, 29107.2 |
| [demucs](../backends/demucs/README.md) | T4 | generate | 545.4, 477.5, 516.8 |
| [flashsr](../backends/flashsr/README.md) | T4 | generate, train | 4341.1, 3924.8, 3853.4, 3641.7, 3159.6 |
| [melodyflow](../backends/melodyflow/README.md) | T4 | generate | 4489.1, 2739.9, 3990.8 |
| [mimi](../backends/mimi/README.md) | T4 | generate, train | 247.4, 198.1, 210.6, 248.6, 176.7 |
| [mimo_audio](../backends/mimo_audio/README.md) | T4 | generate, train | 8875.0, 5760.5, 4251.8, 9413.6 |
| [moss_soundeffect_v2](../backends/moss_soundeffect_v2/README.md) | T4 | generate, train | 11849.3, 7813.5, 7280.1, 6879.9, 872.8 |
| [musegran](../backends/musegran/README.md) | RTX 5090 | generate, train | 10817.3, 10673.7 |
| [musicgen_stem](../backends/musicgen_stem/README.md) | L4 | generate | 5249.2 |
| [musicon_gen](../backends/musicon_gen/README.md) | RTX 5090 | generate, train | 7471.4, 3604.9 |
| [open_qwen_music](../backends/open_qwen_music/README.md) | L4 | generate | 13238.4 |
| [scnet](../backends/scnet/README.md) | T4 | generate, train | 650.9, 632.3, 629.1, 2753.0, 2717.6 |
| [stage](../backends/stage/README.md) | L4 | generate | 3904.8 |
| [step_audio_editx](../backends/step_audio_editx/README.md) | T4 | generate, train | 6748.4, 4039.6, 2067.2, 2586.7 |
| [vevo_1_5](../backends/vevo_1_5/README.md) | T4 | generate, train | 8598.3, 7656.0, 7504.1, 7438.9, 7446.8 |
| [xcodec2](../backends/xcodec2/README.md) | A100-SXM4-40GB | generate | 2524.2, 2445.3, 2659.3 |
| [yourmt3_plus](../backends/yourmt3_plus/README.md) | T4 | generate, train | 441.8, 364.8, 366.4, 540.9 |

Additional `v0.5–v0.6` checks:
- **`acestep`:** L4 BF16 eager inference (`6,043.2 MiB` allocated, 28 steps), `v0.5` Turbo MusicRFM and splicing tests, and `v0.6.0` RTX 5090 Arrange `repaint` smoke (`pre_diff=0`, `post_diff=0`).
- **`acemusic_flash`:** T4 base (`3,519 MiB`) and DiT LoRA training (`3,999 MiB`, 48 kHz output, mean abs diff `0.003350`), plus the fresh `v0.6.0` Blackwell G4 run above.

## Earlier Colab smoke runs (`v0.3–v0.5`)

Short generation or training runs passed on T4/L4 without a uniform PyTorch allocator peak:

| GPU | Backends |
| --- | --- |
| T4 | `audioldm`, `audioldm2`, `jam_0_5`, `lada_band`, `magenta_rt`, `midigpt`, `mmaudio`, `mt3`, `musicgen`, `musicldm`, `notochord`, `riffusion`, `sam_audio`, `so_vits_svc`, `soulx_singer`, `text2score`, `thinksound` |
| L4 | `audiogen`, `audiox`, `blap`, `fluxmusic`, `funmusic`, `futga`, `heartlib`, `humaneness_sv`, `moss_music`, `mufun`, `mulacover`, `muse`, `music_flamingo`, `musilingo`, `mustango`, `songbloom`, `songgen`, `songgeneration`, `sonicverse`, `vocalrender`, `yue` |

## Externally blocked or conflicting

- **`jasco`:** externally blocked; no completed GPU run claimed.
- **`mmt`:** passed T4 with a compatibility patch, but was externally blocked in the closing evaluation and is excluded from the 68-backend total.
