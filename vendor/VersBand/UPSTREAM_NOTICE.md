# VersBand — vendored upstream snapshot

- **Upstream project:** VersBand (AccompBand / VocalBand song generation)
- **Upstream URL:** https://github.com/AaronZ345/VersBand
- **Pinned revision:** `718b17705ff3269becce231ff64f52a1c964246d`
  (recorded in `src/arrietty/assets/vendor.py` `VENDOR_SOURCES["versband"]`)
- **Snapshot date:** 2026-09-05
- **License:** MIT License — retained at `vendor/VersBand/LICENSE.txt`.
  No separate embedded third-party license copies were present in this tree; the bundled
  third-party derivations (HiFi-GAN, BigVGAN, ParallelWaveGAN, CLAP, latent-diffusion `ldm`)
  carry their attribution in their own source headers, which are kept intact.

This directory is a trimmed snapshot: it keeps only what Arrietty needs to run the `versband`
backend, so users can read and modify the code that actually executes.

## Retained from upstream

| Path | Why |
| --- | --- |
| `LICENSE.txt` | Legally required. |
| `configs/ae_accomp.yaml`, `configs/vocal2music.yaml` | Loaded at runtime by `arrietty.training.versband_runtime._load_yaml` from `<vendor_repo>/configs/`; their `target:` entries drive `instantiate_from_config`. |
| `ldm/` (whole package) | The vendor repo root is inserted on `sys.path`; Arrietty imports `ldm.util.instantiate_from_config`, `ldm.models.diffusion.cfm1_audio_sampler.CFMSampler`, and the config targets `ldm.models.autoencoder1d.AutoencoderKL`, `ldm.models.diffusion.cfm1_audio.CFM`, `ldm.modules.diffusionmodules.vocal2music_moe.TxtFlagLargeImprovedDiTV2`, `ldm.modules.encoders.modules.FrozenTextVocalEmbedder`, `ldm.lr_scheduler.LambdaLinearScheduler`, `ldm.modules.losses_audio.contperceptual.LPAPSWithDiscriminator`, plus the `ldm.data.*` dataset targets named in the configs. The package imports its own submodules, so it is kept whole (including `ldm/modules/encoders/CLAP/config.yml`, read by `CLAPWrapper`). `ldm/models/diffusion/cfm1_audio.py` is also the presence marker checked by `scripts/fetch_vendor_assets.py`. |
| `vocoder/` (bigvgan, hifigan, parallel_wavegan) | `vocoder.hifigan.HifiGAN` is imported for waveform synthesis in `arrietty.training.versband`; `vocoder.bigvgan.models.VocoderBigVGAN` is a config target; `vocoder/hifigan/modules/hifigan_nsf.py` imports `vocoder.parallel_wavegan`. |
| `utils/` (`commons/`, `os_utils.py`) | Imported by the kept vocoder code (`utils.commons.ckpt_utils`, `utils.commons.hparams`, which imports `utils.os_utils`). |
| `main.py` | Named as an instantiation target by both configs (`main.AudioLogger`, `main.SpectrogramDataModuleFromConfig`) and is the upstream training entry point. |
| `requirements.txt` | Documents the upstream dependency set that the Arrietty extra for this backend mirrors. |

## Trimmed from this snapshot

- **Docs:** `README.md` (project description, badges, demo links).
- **Demo / evaluation scripts:** `scripts/` (`scripts/test_final.py`, the upstream batch
  inference-and-evaluation entry point; Arrietty generates through
  `src/arrietty/training/versband.py` instead).
- **Standalone preprocessing entry points:** `preprocess/preprocess.py`,
  `preprocess/postprocess.py`, and `preprocess/mel_spec_24k.py`. Arrietty prepares
  dataset features through `src/arrietty/training/versband_data.py`.

No model weights, media samples, notebooks, CI, or Docker files were present in this tree.

Users who need any removed material should fetch the upstream repository at the pinned revision
above.

## Arrietty modifications

The retained runtime configuration files use empty dataset-path defaults. The
CLAP wrapper and caption generator omit standalone developer-machine examples;
their runtime classes are unchanged. The trim is recorded above.

The following redistributed files retain current behavior, limitations and attribution while using neutral comment or documentation wording and omitting identified inactive expressions: `ldm/models/diffusion/ddim.py`.
