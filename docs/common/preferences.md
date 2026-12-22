# Preference datasets and audio rewards

Studio offers three optional inputs on training and inference nodes. A connection saves the policy in the run configuration. Execution depends on the backend and the stage.

| Studio node | When to use it |
| --- | --- |
| Reward Scorer | Compare audio candidates from one prompt. For standalone generation with run-relative outputs, inspect each output’s reward breakdown in the generation manifest. A single candidate has a normalized score of zero. |
| Preference RL | Select LM (`SimPO`, `ORPO`, `KTO`, `TKTO`) and DiT/flow (`CRPO` (Flow-DPO), `SPO`, `Flow-GRPO`) preference losses and a dataset source (`MixGRPO` is available via `flow_grpo.py` and the `rl_polish` Golden Recipe). Supported across flow, diffusion, and autoregressive music training families (including ACE Music Flash); other trainers can call the shared dataset reader and objectives. |
| Multi-LoRA Stack | Combine up to 16 adapters (`MAX_MULTILORA_SLOTS = 16`) with separate LM and DiT scales, merge methods (`linear`, `slerp`, `ties`, `dare`, `svd_orthogonal`, `block_eq_bands`, `measured_eq_profile`), and exports (`arrietty`, `comfyui_acestep`, `kohya_lora`). Supported across vocal, AR, flow, diffusion, and bridge families (including Aria, Notochord, HeartMuLa, MuLaCover, DiffRhythm2, YuE/YuE2, and ACE Music Flash with step intervals). |

For a vocal comparison, supply the lyrics and select `dsp_loudness, dsp_stereo, dsp_structure, dsp_f0, dsp_clipping, whisper_wer`. The library helper `vocal_reward_config()` selects the same signals. The pitch check (`dsp_f0`) estimates a 12 kHz autocorrelation pitch contour and scores voiced fraction multiplied by frame-to-frame pitch stability. Whisper measures transcription errors against the supplied lyrics. Instrumental clips skip that comparison.

## ACE Music Flash preference training

Open the [SimPO and CRPO template](../../configs/acemusic_flash/workflow-preference-rl-simpo-crpo.json) to train both adapters. It uses the BF16 language model and the standard DiT, spec encoder and audio tokenizer. For precomputed music tokens, supply a training manifest that maps each audio file to its `music_tokens_path`.

## Use Studio reviews

Choose a candidate in Paired A/B, reveal the checkpoint, then click **Export preference JSONL**. Save the download as `datasets/preferences.jsonl` in the project or change the path in **ACE Music preference training**. Each export contains one decision with local audio paths. Keep the referenced files available. Check the prompt and lyrics before training, especially for older runs where only the prompt ID was recorded.

To train from all current revealed choices, clear the JSONL path and set `reviews_dir` to the Studio project root. Cleared choices are excluded. Supplying the same decisions through both inputs counts them twice. Studio `Runs` also supports paired A/B feedback with optional defect tags (`metallic_vocal`, `rhythm_drift`, `overcompressed`, `too_quiet`) that can build bounded `online_flow_dpo` or `anti_artifact_slider` follow-up plans.

## Prepare a dataset

Use one JSON object per line. Relative audio paths must stay inside the JSONL directory. Absolute paths must be inside that directory, the configured project root, or the training manifest directory. For raw revealed Studio decisions, use the project containing the run registry and artifact indexes. The following lines show a human preference and a group of four generated candidates.

```jsonl
{"prompt":"Acoustic pop","lyrics":"[Instrumental]","chosen_audio":"a.wav","rejected_audio":"b.wav","source":"reviews","weight":1}
{"prompt":"Acoustic pop","lyrics":"[Instrumental]","candidates":["c.wav","d.wav","e.wav","f.wav"]}
```

Set `preference_source` to `hybrid` to mix both. Human weights are multiplied by `human_pair_weight` (default 2). Automatic ranking uses the best and worst scores, drops ties and gaps below `preference_min_margin`, and weights each surviving pair by its score gap. For pre-ranked pairs use `source: auto` and provide the weight explicitly.

For binary KTO or TKTO, set the training target to `lm`. Each row uses `audio` and a boolean `is_desirable` in place of the two paths. TKTO accepts a nonnegative `token_mask` with one weight per supervised completion token, including the duration plan and any end marker. Zero excludes a token.

At least one token must have positive weight. Weights and mask values must be finite and at most 1,000,000, including the effective pair weight after the human multiplier. KTO and TKTO start each training invocation with a zero baseline. Each microbatch uses the previous moving average of policy log ratios, clamped to zero from below, then updates the average with 10% of the current mean.

For JSONL or Studio reviews, run Dataset Prep separately and reference the prepared clips. A source recording can split into several clips. Inline preparation supports automatic grouping from the prepared manifest.

Set `label_smoothing`, `z_loss_weight`, `dop_weight`, `dit_continuation_prob`, `min_snr_gamma`, `stereo_mrstft_weight`, `ag_repa_weight`, `dispersive_weight`, and `contrastive_fm_weight` to zero for preference training. These options apply to supervised objectives.

## Choose rewards

The default DSP group scores loudness and peak safety, stereo coherence, and structure with silence, tempo and key stability. Neural scoring is off by default. Explicit components require the corresponding package and model weights (including Apache-2.0 `tunejury` via `TUNEJURY_CHECKPOINT`). Automatic neural discovery checks installed commercial scorers. Whisper WER is skipped for instrumental tracks. Keep at least two active components after this filter.

`SongEval`, `MuQ-MuLan`, and `tunejury_full` (CC-BY-NC-4.0) require explicit non-commercial opt-in (`allow_non_commercial_rewards=True`). The SongEval integration accepts a local `songeval.score` adapter or a `songeval.eval.Synthesizer` installation with `SONGEVAL_CHECKPOINT` pointing to its weights. Review the terms for each model and recording before use.

Flow-GRPO uses the audio decoder and a group of SDE rollouts conditioned on music tokens (single-step mode limits clips to 15 seconds with one sampled stochastic transition per rollout and adapter-bypass base evaluation). The hybrid `MixGRPO` mode (`flow_grpo.py` / `rl_polish` recipe) supports clips up to 30 seconds using a sliding SDE window with deterministic ODE steps outside the window and a group diversity penalty.
