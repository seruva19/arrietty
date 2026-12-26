from __future__ import annotations

import os
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from arrietty.config import ConfigError, RunConfig
from arrietty.configs.music_policies import VOCAL_BACKENDS, VENDOR_BRIDGES
from arrietty.training import music_host
from arrietty.generation_capabilities import GENERATION_ADAPTER_POLICIES
from arrietty.model_backends.registry import get_backend_module
from arrietty.training.runtime_io import emit_run_event, run_subprocess, update_run_metrics
from arrietty.training.runtime_state import ManagedRun


def execute_backend_run(managed: ManagedRun, config: RunConfig) -> None:
    if os.environ.get("MPLBACKEND", "").startswith("module://"):
        os.environ["MPLBACKEND"] = "Agg"
    if config.trainer.backend in VENDOR_BRIDGES:
        music_host.export_reviews(config, managed.record.output_dir)
    suite = getattr(getattr(config, "eval", None), "prompt_suite", None)
    if suite is not None:
        from arrietty.training.evaluation_grid_runtime import preflight_grid

        preflight_grid(config)
    if getattr(config, "run_mode", "train") == "generate":
        if suite is not None:
            _execute_generate(managed, config)
            return
        if (getattr(config.eval, "output_policy", "legacy_explicit") == "run_relative"
                and getattr(managed.record, "run_mode", "generate") == "generate"):
            from arrietty.training.eval_outputs import prepare_standalone_outputs

            journal = prepare_standalone_outputs(managed, config)
            try:
                _execute_generate(managed, config, journal=journal)
                if (getattr(config, "reward_scorer", None) and not managed.stop_event.is_set()
                        and not any("reward_rank" in item for item in journal.payload["outputs"])):
                    from arrietty.training.rewards import score_generated_audio

                    score_generated_audio(config, journal.payload["outputs"])
            except BaseException as exc:
                try:
                    journal.finish(error=exc)
                except Exception:
                    pass  # Do not replace the original backend failure.
                raise
            journal.finish()
        elif getattr(config, "reward_scorer", None):
            _score_legacy_generation(managed, config)
        else:
            _execute_generate(managed, config)
        return
    backend = config.trainer.backend
    contract = _runtime_contract(backend, "train")
    kind = contract[0]
    if kind == "native":
        _execute_native_trainer(managed, config, _backend_label(backend), contract[1], contract[2])
    elif kind == "managed":
        _load_callable(contract[1], contract[2])(managed, config)
    else:
        raise ConfigError(f"Unsupported training runtime {kind!r} for backend {backend}")
    _sample_after_training(managed, config)


def _score_legacy_generation(managed, config):
    import json
    from arrietty.configs.eval import backend_output_fields
    from arrietty.training.rewards import score_generated_audio

    root = managed.record.output_dir
    backend = config.trainer.backend
    section = getattr(config, backend, None)
    destinations = [root, config.eval.audio_output]
    destinations.extend(getattr(section, name, None) for name in backend_output_fields(backend))
    if config.eval.candidate_count > 1:
        destinations.extend(_candidate_output(config.eval.audio_output, root, i + 1)
                            for i in range(config.eval.candidate_count))

    def snapshot():
        return {p.resolve(): stamp for dest in destinations if dest
                for p, stamp in music_host.candidate_files(Path(dest)).items()}

    before = snapshot()
    _execute_generate(managed, config)
    if managed.stop_event.is_set():
        return
    outputs = [{"path": str(path), "status": "generated"} for path, stamp in sorted(snapshot().items())
               if before.get(path) != stamp and not path.is_relative_to(root.resolve() / "preference_audio")]
    score_generated_audio(config, outputs)
    (root / "generated_rewards.json").write_text(json.dumps(outputs, indent=2), encoding="utf-8")


def _sample_after_training(managed: ManagedRun, config: RunConfig) -> None:
    from arrietty.configs.audio_midi import VARIANTS
    if managed.record.status != "running" or config.trainer.backend in VARIANTS.keys() | {"magenta_rt"}:
        return
    if config.trainer.backend == "yingmusic_singer" and not config.yingmusic_singer.can_sample:
        return
    import gc

    from arrietty.training.checkpoint_evaluation import evaluate_saved_checkpoints
    from arrietty.training.post_train_sample import BUILTIN_SAMPLING_BACKENDS, build_post_train_sample_config

    if config.eval.prompt_suite is not None:
        from arrietty.training.evaluation_grid_runtime import preflight_grid

        preflight_grid(config)
        if config.trainer.sample_every_n_epochs <= 0 and not config.eval.evaluate_saved_checkpoints:
            return
        if evaluate_saved_checkpoints(managed, config, _execute_generate):
            return
        sample_config = build_post_train_sample_config(config, managed.record.output_dir, managed.record.sample_dir)
        emit_run_event(managed, level="info", kind="checkpoint_sample", message="Generating samples from the final adapter.")
        _execute_generate(managed, sample_config)
        return
    if config.trainer.sample_every_n_epochs <= 0:
        return
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
    if evaluate_saved_checkpoints(managed, config, _execute_generate):
        return
    if config.trainer.backend in BUILTIN_SAMPLING_BACKENDS:
        return
    try:
        sample_config = build_post_train_sample_config(config, managed.record.output_dir, managed.record.sample_dir)
    except ConfigError as exc:
        if config.trainer.backend != "deepafx_st" or "two distinct configured local WAV paths" not in str(exc):
            raise
        emit_run_event(managed, level="warning", kind="sample", message=str(exc))
        return
    emit_run_event(managed, level="info", kind="sample", message="Generating a sample from the final adapter.")
    _execute_generate(managed, sample_config)


def _execute_generate(managed: ManagedRun, config: RunConfig, *, journal=None, variant: str | None = None,
                      run_dir: Path | None = None) -> None:
    if config.eval.prompt_suite is not None:
        if journal is not None or run_dir is not None:
            raise ConfigError("A PromptSuite owns its grid output journal and destinations.")
        from arrietty.training.evaluation_grid_runtime import execute_standalone_grid

        execute_standalone_grid(managed, config, _execute_generate)
        return
    if config.trainer.backend in VENDOR_BRIDGES and getattr(config, "multilora_stack", None):
        from arrietty.training.music_vendor_lora import vendor_stack

        config = vendor_stack(config, run_dir or managed.record.output_dir)
    if run_dir is not None:
        if journal is not None or config.eval.compare_base or config.eval.candidate_count != 1:
            raise ConfigError("A grid scalar dispatch must contain exactly one non-comparison attempt.")
        if getattr(config.eval, "search_mode", "none") != "none":
            _execute_search_generate(managed, config, run_dir=run_dir)
        else:
            _execute_single_generate_impl(managed, config, run_dir=run_dir)
        return
    if journal is not None and managed.stop_event.is_set():
        return
    if config.eval.compare_base:
        if config.trainer.backend == "ezaudio":
            if _generic_selected_adapter(config) is None:
                base = replace(config, eval=replace(config.eval, compare_base=False))
                if journal is None:
                    _execute_single_generate(managed, base)
                else:
                    _dispatch_generate(managed, base, journal, variant)
            else:
                _execute_ezaudio_comparison(managed, config, journal=journal)
            return
        if config.trainer.backend == "folkrnn":
            if config.eval.adapter_path is None and config.folkrnn.adapter_path is None:
                base = replace(config, eval=replace(config.eval, compare_base=False))
                if journal is None:
                    _execute_single_generate(managed, base)
                else:
                    _dispatch_generate(managed, base, journal, variant)
            else:
                _execute_folkrnn_comparison(managed, config, journal=journal)
            return
        if config.trainer.backend == "deepafx_st":
            _execute_deepafx_st_comparison(managed, config, journal=journal)
            return
        if config.trainer.backend == "rift_svc":
            _execute_rift_svc_comparison(managed, config, journal=journal)
            return
        if (_generic_selected_adapter(config) is None
                and GENERATION_ADAPTER_POLICIES.get(config.trainer.backend) == "optional-base"):
            config = replace(config, eval=replace(config.eval, compare_base=False))
        else:
            _execute_comparison(managed, config, journal=journal)
            return
    if getattr(config.eval, "search_mode", "none") != "none":
        _dispatch_single(managed, config, journal, variant, None)
        return
    candidate_count = config.eval.candidate_count
    if candidate_count > 1:
        rank = config.trainer.backend in VENDOR_BRIDGES | {"tangoflux"} or (
            config.trainer.backend in VOCAL_BACKENDS and getattr(config, "reward_scorer", None) is not None
        )
        outputs = []
        first = len(journal.payload["outputs"]) if rank and journal else 0
        for index in range(candidate_count):
            if managed.stop_event.is_set():
                return
            candidate_number = index + 1
            candidate_seed = (config.audiox.seed if config.trainer.backend == "audiox" else config.eval.seed) + index
            candidate_eval = replace(
                config.eval,
                seed=candidate_seed,
                candidate_count=1,
                audio_output=_candidate_output(config.eval.audio_output, managed.record.output_dir, candidate_number),
            )
            candidate_updates = {"eval": candidate_eval}
            if index and config.trainer.backend == "acemusic_flash":
                from arrietty.training.acemusic_flash import without_multilora_export

                candidate_updates["acemusic_flash"] = without_multilora_export(config.acemusic_flash)
            if config.trainer.backend == "audiox":
                candidate_updates["audiox"] = replace(config.audiox, seed=candidate_seed)
            if index and getattr(config, "multilora_stack", None):
                candidate_updates["multilora_stack"] = replace(config.multilora_stack, multilora_export_path=None)
            candidate_config = replace(config, **candidate_updates)
            emit_run_event(
                managed,
                level="info",
                kind="candidate",
                message=f"Generating candidate {candidate_number}/{candidate_count}.",
                payload={"candidate": candidate_number, "candidate_count": candidate_count, "seed": candidate_config.eval.seed},
            )
            if rank and journal is None:
                destination = candidate_eval.audio_output
                if config.trainer.backend == "acestep":
                    destination = managed.record.output_dir / destination
                before = music_host.candidate_files(destination)
            _dispatch_single(managed, candidate_config, journal, variant, candidate_number)
            if rank and journal is None:
                outputs.extend({"path": str(path), "status": "generated"}
                               for path, stamp in music_host.candidate_files(destination).items()
                               if before.get(path) != stamp)
        if rank and not managed.stop_event.is_set():
            if journal:
                outputs = journal.payload["outputs"][first:]
            root = managed.record.output_dir / variant if variant else managed.record.output_dir
            root.mkdir(parents=True, exist_ok=True)
            best = music_host.rank_candidates(config, root, outputs)
            emit_run_event(managed, level="info", kind="candidate", message="Ranked audio candidates.",
                           payload={"best_candidate": str(best)})
        return
    _dispatch_single(managed, config, journal, variant, None)


def _dispatch_single(managed, config, journal, variant, candidate) -> None:
    if journal is None:
        _execute_single_generate(managed, config)
    else:
        _execute_single_generate(managed, config, journal=journal, variant=variant, candidate=candidate)


def _dispatch_generate(managed, config, journal, variant) -> None:
    if journal is None:
        _execute_generate(managed, config)
    else:
        _execute_generate(managed, config, journal=journal, variant=variant)


_SECTION_ADAPTER_BACKENDS = frozenset({"tria", "ultimate_drums", "midigpt"})


def _generic_selected_adapter(config: RunConfig) -> Path | None:
    backend = config.trainer.backend
    if backend == "acemusic_flash":
        section = config.acemusic_flash
        return (config.eval.adapter_path or section.dit_adapter_path
                or next((slot.adapter_path for slot in section.multilora_slots), None))
    if backend == "yue2" and (config.eval.ar_adapter_path or config.eval.nar_adapter_path):
        return config.eval.adapter_path or config.eval.ar_adapter_path or config.eval.nar_adapter_path
    if backend == "rule_guided_music":
        return config.eval.adapter_path or config.rule_guided_music.adapter_path
    if backend == "minimax_music3":
        return config.eval.adapter_path or config.minimax_music3.ar_adapter_path
    if backend in _SECTION_ADAPTER_BACKENDS:
        return getattr(config, backend).adapter_path or config.eval.adapter_path
    stack = getattr(config, "multilora_stack", None)
    if stack and stack.multilora_slots and config.eval.adapter_path is None:
        return stack.multilora_slots[0].adapter_path
    return config.eval.adapter_path


def _comparison_root(managed: ManagedRun, config: RunConfig) -> Path:
    configured_output = config.eval.audio_output
    root = managed.record.output_dir / "comparison"
    if configured_output is not None and managed.record.sample_dir in configured_output.parents:
        root = configured_output / "comparison"
    return root


def _execute_comparison(managed: ManagedRun, config: RunConfig, *, journal=None) -> None:
    selected_adapter = _generic_selected_adapter(config)
    if selected_adapter is None:
        raise ConfigError("Base-vs-model comparison requires a selected adapter.")
    if config.trainer.backend == "stable_audio3":
        _execute_stable_audio3_comparison(managed, config, journal=journal)
        return

    comparison_root = _comparison_root(managed, config)
    optional_base = (config.trainer.backend == "yue2"
                     or GENERATION_ADAPTER_POLICIES.get(config.trainer.backend) == "optional-base")
    baseline_context = (nullcontext(None) if optional_base else
                        TemporaryDirectory(prefix="base-adapter-", dir=managed.record.output_dir))
    with baseline_context as temporary:
        base_adapter = None
        if not optional_base:
            from arrietty.training.adapter_baseline import materialize_zero_adapter

            base_adapter = materialize_zero_adapter(selected_adapter, Path(temporary))
        trained_label = "Trained model" if optional_base else "Trained LoRA"
        variants = (("base", "Base model", base_adapter), ("lora", trained_label, selected_adapter))
        if config.trainer.backend == "acemusic_flash" and config.eval.seed < 0:
            from secrets import randbits

            config = replace(config, eval=replace(config.eval, seed=randbits(32)))
        for key, label, adapter in variants:
            if managed.stop_event.is_set():
                return
            eval_config = replace(
                config.eval,
                adapter_path=adapter,
                compare_base=False,
                audio_output=comparison_root / key,
            )
            updates = {"eval": eval_config}
            if getattr(config, "multilora_stack", None):
                if key == "base":
                    updates["multilora_stack"] = None
                else:
                    updates["eval"] = replace(eval_config, adapter_path=config.eval.adapter_path)
            if config.trainer.backend == "yue2":
                if key == "base":
                    updates["eval"] = replace(eval_config, adapter_path=None, ar_adapter_path=None, nar_adapter_path=None)
                    updates["yue2"] = replace(config.yue2, generation_mode="base", nar_companion="none")
                else:
                    updates["eval"] = replace(eval_config, adapter_path=config.eval.adapter_path)
            if config.trainer.backend == "acemusic_flash":
                if key == "base":
                    from arrietty.training.acemusic_flash import baseline_section

                    updates["acemusic_flash"] = baseline_section(config)
                else:
                    updates["eval"] = replace(eval_config, adapter_path=config.eval.adapter_path)
            if config.trainer.backend == "rule_guided_music" and key == "base":
                updates["rule_guided_music"] = replace(config.rule_guided_music, adapter_path=None)
            if config.trainer.backend == "minimax_music3":
                if key == "base":
                    updates["minimax_music3"] = replace(config.minimax_music3, ar_adapter_path=None)
                else:
                    updates["eval"] = replace(eval_config, adapter_path=config.eval.adapter_path)
            if config.trainer.backend in _SECTION_ADAPTER_BACKENDS:
                section = getattr(config, config.trainer.backend)
                updates[config.trainer.backend] = replace(section, adapter_path=adapter)
            variant_config = replace(config, **updates)
            emit_run_event(
                managed,
                level="info",
                kind="comparison",
                message=f"Generating {label} comparison sample.",
                payload={"variant": key, "seed": config.audiox.seed if config.trainer.backend == "audiox" else config.eval.seed},
            )
            _dispatch_generate(managed, variant_config, journal, key)
            _clear_generation_memory()


def _execute_stable_audio3_comparison(managed: ManagedRun, config: RunConfig, *, journal=None) -> None:
    """Use upstream strength zero to recover the exact original DoRA base weights."""
    comparison_root = _comparison_root(managed, config)
    variants = (("base", "Base model", 0.0), ("lora", "Trained LoRA", config.stable_audio3.lora_strength))
    for key, label, strength in variants:
        if managed.stop_event.is_set():
            return
        variant_config = replace(
            config,
            eval=replace(config.eval, compare_base=False, audio_output=comparison_root / key),
            stable_audio3=replace(config.stable_audio3, lora_strength=strength),
        )
        emit_run_event(
            managed,
            level="info",
            kind="comparison",
            message=f"Generating {label} comparison sample.",
            payload={"variant": key, "seed": config.eval.seed, "lora_strength": strength},
        )
        _dispatch_generate(managed, variant_config, journal, key)
        _clear_generation_memory()


def _execute_folkrnn_comparison(managed: ManagedRun, config: RunConfig, *, journal=None) -> None:
    """Compare symbolic continuations without inventing a synthetic adapter."""
    selected = config.folkrnn.adapter_path or config.eval.adapter_path
    if selected is None:
        raise ConfigError("folk-rnn comparison requires an adapter")
    comparison_root = _comparison_root(managed, config) if journal is not None else managed.record.output_dir / "comparison"
    for label, adapter in (("base", None), ("lora", selected)):
        if managed.stop_event.is_set():
            return
        if journal is None:
            variant = replace(
                config,
                eval=replace(config.eval, adapter_path=None, compare_base=False),
                folkrnn=replace(config.folkrnn, adapter_path=adapter,
                                output_path=comparison_root / f"{label}.abc"),
            )
        else:
            variant = replace(
                config,
                eval=replace(config.eval, adapter_path=None, compare_base=False,
                             audio_output=comparison_root / label),
                folkrnn=replace(config.folkrnn, adapter_path=adapter, output_path=None),
            )
        emit_run_event(managed, level="info", kind="comparison",
                       message=f"Generating folk-rnn {label} ABC sample.", payload={"variant": label})
        if journal is None:
            _execute_single_generate(managed, variant)
        else:
            _dispatch_generate(managed, variant, journal, label)
        _clear_generation_memory()


def _execute_ezaudio_comparison(managed: ManagedRun, config: RunConfig, *, journal=None) -> None:
    """Use the identical pinned base and seed, without a fabricated PEFT adapter."""
    comparison_root = _comparison_root(managed, config) if journal is not None else managed.record.output_dir / "comparison"
    for label, adapter in (("base", None), ("lora", config.eval.adapter_path)):
        if managed.stop_event.is_set():
            return
        variant = replace(config, multilora_stack=None if label == "base" else config.multilora_stack,
                          eval=replace(config.eval, adapter_path=adapter,
                                                compare_base=False,
                                                audio_output=comparison_root / label))
        emit_run_event(managed, level="info", kind="comparison",
                       message=f"Generating EzAudio {label} WAV sample.", payload={"variant": label})
        if journal is None:
            _execute_single_generate(managed, variant)
        else:
            _dispatch_generate(managed, variant, journal, label)
        _clear_generation_memory()


def _execute_rift_svc_comparison(managed: ManagedRun, config: RunConfig, *, journal=None) -> None:
    """Compare the released null-speaker base with the selected full fine-tune."""
    if config.eval.adapter_path is None:
        raise ConfigError("RIFT-SVC comparison requires a selected full-state adapter")
    comparison_root = _comparison_root(managed, config)
    for label, adapter, speaker in (
        ("base", None, ""),
        ("trained", config.eval.adapter_path, config.rift_svc.speaker),
    ):
        if managed.stop_event.is_set():
            return
        variant = replace(
            config,
            eval=replace(config.eval, adapter_path=adapter, compare_base=False,
                         audio_output=comparison_root / label),
            rift_svc=replace(config.rift_svc, speaker=speaker),
        )
        emit_run_event(managed, level="info", kind="comparison",
                       message=f"Generating RIFT-SVC {label} WAV sample.",
                       payload={"variant": label, "seed": config.eval.seed})
        if journal is None:
            _execute_single_generate(managed, variant)
        else:
            _dispatch_generate(managed, variant, journal, label)
        _clear_generation_memory()


def _execute_deepafx_st_comparison(managed: ManagedRun, config: RunConfig, *, journal=None) -> None:
    """Compare the pinned base with controller LoRA without fabricating an adapter."""
    selected = config.deepafx_st.adapter_path or config.eval.adapter_path
    if selected is None:
        raise ConfigError("DeepAFx-ST comparison requires a selected adapter")
    comparison_root = _comparison_root(managed, config) if journal is not None else managed.record.output_dir / "comparison"
    for label, adapter in (("base", None), ("lora", selected)):
        if managed.stop_event.is_set():
            return
        if journal is None:
            variant = replace(config, eval=replace(config.eval, adapter_path=adapter,
                                                    compare_base=False),
                              deepafx_st=replace(config.deepafx_st, adapter_path=adapter,
                                                   output_path=comparison_root / f"{label}.wav"))
        else:
            variant = replace(config, eval=replace(config.eval, adapter_path=adapter,
                                                    compare_base=False, audio_output=comparison_root / label),
                              deepafx_st=replace(config.deepafx_st, adapter_path=adapter, output_path=None))
        emit_run_event(managed, level="info", kind="comparison",
                       message=f"Generating DeepAFx-ST {label} WAV sample.", payload={"variant": label})
        if journal is None:
            _execute_single_generate(managed, variant)
        else:
            _dispatch_generate(managed, variant, journal, label)
        _clear_generation_memory()


def _clear_generation_memory() -> None:
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _candidate_output(configured: Path | None, run_dir: Path, candidate: int) -> Path:
    base = configured or (run_dir / "inference")
    if base.suffix:
        return base.with_name(f"{base.stem}-candidate-{candidate:02d}{base.suffix}")
    return base / f"candidate-{candidate:02d}"


def _execute_single_generate(managed: ManagedRun, config: RunConfig, *, journal=None,
                             variant: str | None = None, candidate: int | None = None) -> None:
    if config.eval.prompt_suite is not None:
        if journal is not None:
            raise ConfigError("A PromptSuite owns its grid output journal.")
        _execute_generate(managed, config)
        return
    if journal is None:
        _execute_single_generate_impl(managed, config)
        return
    routed = journal.route_config(config)
    with journal.attempt(routed, variant=variant, candidate=candidate):
        _execute_single_generate_impl(managed, routed)


def _execute_single_generate_impl(managed: ManagedRun, config: RunConfig, *, run_dir: Path | None = None) -> None:
    if config.eval.prompt_suite is not None:
        _execute_generate(managed, config)
        return
    if getattr(config.eval, "search_mode", "none") != "none":
        _execute_search_generate(managed, config, run_dir=run_dir)
        return
    backend = config.trainer.backend
    managed.record.stage = "generate"
    contract = _runtime_contract(backend, "generate")
    kind = contract[0]
    if kind == "native":
        if run_dir is None:
            _execute_native_trainer(managed, config, f"{_backend_label(backend)} generation", contract[1], contract[2])
        else:
            _execute_native_trainer(managed, config, f"{_backend_label(backend)} generation", contract[1], contract[2], run_dir=run_dir)
        return
    if kind == "subprocess":
        build_commands = _load_callable(contract[1], contract[2])
        commands = build_commands(config, run_dir=run_dir if run_dir is not None else managed.record.output_dir)
        # Same path-safety reasoning as training: root cwd at the output dir, anchor env at vendor.
        vendor_repo = _require_vendor_repo(config)
        for index, command in enumerate(commands, start=1):
            emit_run_event(
                managed,
                level="info",
                kind="launch",
                message=f"Launching {_backend_label(backend)} generation pass {index}/{len(commands)}.",
                payload={"command": command},
            )
            run_subprocess(managed, command, cwd=config.output_dir, env_root=vendor_repo)
        return
    raise ConfigError(f"Unsupported generation runtime {kind!r} for backend {backend}")


def _runtime_contract(backend: str, operation: str) -> tuple[str, ...]:
    try:
        module = get_backend_module(backend)
    except KeyError as exc:
        raise ConfigError(f"Unsupported backend: {backend}") from exc
    contract = getattr(module, "RUNTIME_CONTRACT", None)
    entry = contract.get(operation) if isinstance(contract, dict) else None
    if not isinstance(entry, tuple) or not entry or not all(isinstance(item, str) and item for item in entry):
        raise ConfigError(f"Backend {backend} does not declare a valid {operation} runtime contract")
    return entry


def _backend_label(backend: str) -> str:
    return str(getattr(get_backend_module(backend), "GRAPH_NAME", backend))


def _load_callable(module_name: str, fn_name: str):
    module = __import__(module_name, fromlist=[fn_name])
    return getattr(module, fn_name)


def _execute_native_trainer(
    managed: ManagedRun,
    config: RunConfig,
    label: str,
    module_name: str,
    fn_name: str,
    *,
    run_dir: Path | None = None,
) -> None:
    module = __import__(module_name, fromlist=[fn_name])
    trainer_fn = getattr(module, fn_name)
    operation = getattr(config, "run_mode", "train")
    managed.record.stage = "generate" if operation == "generate" else "train"
    preview = operation == "generate" and managed.record.run_mode == "train"

    def update_metrics(current_step: int, total_steps: int, metrics: dict[str, Any]) -> None:
        if preview:
            # Checkpoint samples share the outer training record. Their local
            # counters must not become run metrics, including in worker replay.
            emit_run_event(
                managed,
                level="info",
                kind="generate",
                message=f"Generation step {current_step}/{total_steps or '?'}",
                payload={**metrics, "current_step": current_step, "total_steps": total_steps},
            )
            return
        update_run_metrics(managed, current_step=current_step, total_steps=total_steps, metrics=metrics)

    emit_run_event(managed, level="info", kind="launch", message=f"Launching arrietty-native {label}.")
    cancellation = {"cancel_requested": managed.stop_event.is_set} if config.trainer.backend == "lada_band" else {}
    def log_event(level, kind, message, payload=None):
        # Grid sample events are emitted only after the grid inspects the intended output.
        if run_dir is not None and kind == "sample":
            return
        emit_run_event(managed, level=level, kind=kind, message=message, payload=payload)

    trainer_fn(
        config,
        run_dir=run_dir if run_dir is not None else managed.record.output_dir,
        log_event=log_event,
        update_metrics=update_metrics,
        **cancellation,
    )


def _require_vendor_repo(config: RunConfig) -> Path:
    vendor_repo = config.trainer.vendor_repo
    if vendor_repo is None:
        raise ConfigError(f"{config.trainer.backend} vendor_repo is required.")
    return vendor_repo


def _execute_search_generate(
    managed: ManagedRun,
    config: RunConfig,
    *,
    run_dir: Path | None = None,
) -> None:
    """Execute equal-NFE sequential Best-of-N or zero-order search with O(1) trial cleanup."""
    import hashlib
    import json
    import shutil
    import tempfile

    from arrietty.configs.eval import BACKEND_OUTPUT_FIELDS
    from arrietty.training.artifact_index import _AUDIO_SUFFIXES, _SAMPLE_SUFFIXES
    from arrietty.training.eval_outputs import _is_media
    from arrietty.training.evaluation_grid_config import _SECTION_FIELDS
    from arrietty.training.inference_search import (
        resolve_equal_nfe_budget,
        sequential_best_of_n,
        zero_order_search,
    )
    from arrietty.training.rewards import CompositeRewardScorer, reward_lyrics, reward_prompt

    if managed.stop_event.is_set():
        return

    mode = str(getattr(config.eval, "search_mode", "none"))
    backend = config.trainer.backend
    effective_run_dir = Path(run_dir) if run_dir is not None else Path(managed.record.output_dir)
    baseline_steps = max(1, int(config.eval.steps))
    baseline_candidates = max(1, int(config.eval.candidate_count))
    search_candidates = int(config.eval.search_candidates)
    total_nfe_budget = int(config.eval.search_total_nfe_budget)
    verifier_fallback = bool(config.eval.search_verifier_fallback)
    base_seed = int(config.audiox.seed if backend == "audiox" else config.eval.seed)

    # Fail closed before launching any backend pass if the NFE budget is invalid.
    resolve_equal_nfe_budget(
        baseline_steps=baseline_steps,
        baseline_candidates=baseline_candidates,
        search_candidates=search_candidates,
        total_nfe_budget=total_nfe_budget,
    )

    prompt_text = reward_prompt(config)
    lyrics_text = reward_lyrics(config)
    scorer = (
        CompositeRewardScorer(config.reward_scorer)
        if getattr(config, "reward_scorer", None) is not None
        else None
    )
    mir_constraints = None

    def _discard_trial(payload: Any) -> None:
        if isinstance(payload, dict):
            trial_root = payload.get("trial_root")
            if isinstance(trial_root, Path):
                shutil.rmtree(trial_root, ignore_errors=True)

    with TemporaryDirectory(prefix="arrietty-search-") as scratch_dir_str:
        scratch_root = Path(scratch_dir_str)
        trial_counter = 0

        def _run_trial(raw_seed: int, step_budget: int) -> dict[str, Any]:
            nonlocal trial_counter
            idx = trial_counter
            trial_counter += 1
            clean_seed = int(raw_seed) & 0x7FFF_FFFF

            trial_root = scratch_root / f"trial-{idx:03d}"
            trial_run_dir = trial_root / "run"
            trial_out_dir = trial_root / "out"
            trial_run_dir.mkdir(parents=True, exist_ok=True)
            trial_out_dir.mkdir(parents=True, exist_ok=True)

            orig_audio_output = config.eval.audio_output
            primary_box = trial_out_dir / "primary"
            if orig_audio_output is not None:
                primary_box.mkdir(parents=True, exist_ok=True)
                leaf_name = orig_audio_output.name or "output"
                trial_audio_output: Path | None = primary_box / leaf_name
            else:
                trial_audio_output = None

            trial_eval = replace(
                config.eval,
                search_mode="none",
                candidate_count=1,
                steps=int(step_budget),
                seed=clean_seed,
                audio_output=trial_audio_output,
            )
            updates: dict[str, Any] = {"eval": trial_eval}
            section_patches: dict[str, dict[str, Any]] = {}
            for logical, (sec_name, sec_field) in _SECTION_FIELDS.get(backend, {}).items():
                sec_obj = getattr(config, sec_name, None)
                if sec_obj is None or not hasattr(sec_obj, sec_field):
                    continue
                if logical == "steps":
                    section_patches.setdefault(sec_name, {})[sec_field] = int(step_budget)
                elif logical == "seed":
                    section_patches.setdefault(sec_name, {})[sec_field] = clean_seed

            backend_targets: dict[str, tuple[Path, Path]] = {}
            orig_backend_sec = getattr(config, backend, None)
            if orig_backend_sec is not None:
                for b_field in BACKEND_OUTPUT_FIELDS.get(backend, {}):
                    orig_val = getattr(orig_backend_sec, b_field, None)
                    if orig_val is not None:
                        orig_b_path = Path(orig_val)
                        b_box = trial_out_dir / "backend" / b_field
                        b_box.mkdir(parents=True, exist_ok=True)
                        trial_b_path = b_box / (orig_b_path.name or f"generated{orig_b_path.suffix}")
                        section_patches.setdefault(backend, {})[b_field] = trial_b_path
                        backend_targets[b_field] = (b_box, orig_b_path)

            for sec_name, patch in section_patches.items():
                updates[sec_name] = replace(getattr(config, sec_name), **patch)

            if idx > 0 and backend == "acemusic_flash":
                from arrietty.training.acemusic_flash import without_multilora_export

                base_flash = updates.get("acemusic_flash", config.acemusic_flash)
                updates["acemusic_flash"] = without_multilora_export(base_flash)
            if idx > 0 and getattr(config, "multilora_stack", None) is not None:
                updates["multilora_stack"] = replace(config.multilora_stack, multilora_export_path=None)

            trial_config = replace(config, **updates)
            emit_run_event(
                managed,
                level="info",
                kind="inference_search_trial",
                message=f"Running {mode} trial {idx + 1}/{search_candidates} ({step_budget} NFE).",
                payload={"trial": idx, "seed": clean_seed, "allocated_nfe": int(step_budget)},
            )
            _execute_single_generate_impl(managed, trial_config, run_dir=trial_run_dir)

            media_files = sorted(
                p
                for p in trial_root.rglob("*")
                if p.is_file() and (_is_media(p) or p.suffix.lower() in _SAMPLE_SUFFIXES)
            )
            audio_files = [p for p in media_files if p.suffix.lower() in _AUDIO_SUFFIXES]
            return {
                "trial_index": idx,
                "seed": clean_seed,
                "steps": int(step_budget),
                "trial_root": trial_root,
                "trial_run_dir": trial_run_dir,
                "primary_box": primary_box,
                "orig_audio_output": orig_audio_output,
                "backend_targets": backend_targets,
                "media_files": media_files,
                "audio_files": audio_files,
            }

        def _verify_trial(payload: dict[str, Any]) -> dict[str, Any]:
            nonlocal mir_constraints
            audio_files: list[Path] = payload["audio_files"]
            media_files: list[Path] = payload["media_files"]
            if scorer is not None:
                if not audio_files:
                    raise ValueError("Search trial produced no audio artifact for reward verification")
                res = scorer.score([audio_files[0]], prompt=prompt_text, lyrics=lyrics_text)[0]
                if res.breakdown:
                    weights = [float(scorer.config.weights.get(k, 1.0)) for k in res.breakdown]
                    values = [float(res.breakdown[k]) for k in res.breakdown]
                    w_sum = sum(weights)
                    raw_total = (
                        sum(v * w for v, w in zip(values, weights)) / w_sum
                        if w_sum > 0.0
                        else float(res.score)
                    )
                else:
                    raw_total = float(res.score)
                return {"score": raw_total, "breakdown": dict(res.breakdown)}
            if audio_files:
                import soundfile as sf
                from arrietty.training.verifiable_rewards import (
                    parse_mir_constraints_from_prompt,
                    score_graded_mir,
                )

                if mir_constraints is None:
                    mir_constraints = parse_mir_constraints_from_prompt(prompt_text)
                samples, sr = sf.read(str(audio_files[0]), always_2d=True, dtype="float32")
                mir_res = score_graded_mir(samples.T, sample_rate=int(sr), constraints=mir_constraints)
                return {
                    "score": float(mir_res.total_score),
                    "breakdown": {
                        "deterministic_dsp": float(mir_res.deterministic_score),
                        "estimated_mir": float(mir_res.estimated_score),
                    },
                }
            if media_files and all(p.stat().st_size > 0 for p in media_files):
                return {"score": 1.0, "breakdown": {"valid_artifact": 1.0}}
            raise ValueError("Search trial produced no verifiable media output")

        if mode == "sequential_best_of_n":
            result = sequential_best_of_n(
                _run_trial,
                _verify_trial,
                seed=base_seed,
                search_candidates=search_candidates,
                baseline_steps=baseline_steps,
                baseline_candidates=baseline_candidates,
                total_nfe_budget=total_nfe_budget,
                verifier_fallback=verifier_fallback,
                on_discard=_discard_trial,
                should_stop=managed.stop_event.is_set,
            )
        elif mode == "zero_order":
            def _latent_trial(proposal_latent: Any, step_budget: int) -> dict[str, Any]:
                arr = proposal_latent.detach().cpu().contiguous().numpy()
                digest = hashlib.blake2b(arr.tobytes(), digest_size=8).digest()
                derived_seed = int.from_bytes(digest, "little") & 0x7FFF_FFFF
                return _run_trial(derived_seed, step_budget)

            result = zero_order_search(
                _latent_trial,
                _verify_trial,
                noise_shape=(64,),
                seed=base_seed,
                search_candidates=search_candidates,
                baseline_steps=baseline_steps,
                baseline_candidates=baseline_candidates,
                total_nfe_budget=total_nfe_budget,
                step_scale=float(config.eval.search_step_scale),
                proposal_mode=str(config.eval.search_proposal_mode),
                verifier_fallback=verifier_fallback,
                on_discard=_discard_trial,
                should_stop=managed.stop_event.is_set,
            )
        else:
            raise ConfigError(f"Unsupported eval.search_mode: {mode}")

        winner = result.best_candidate
        if isinstance(winner, dict):
            orig_audio_output = winner["orig_audio_output"]
            primary_box: Path = winner["primary_box"]
            if orig_audio_output is not None and primary_box.is_dir():
                dest_audio = (
                    effective_run_dir / orig_audio_output
                    if not orig_audio_output.is_absolute() and backend == "acestep"
                    else orig_audio_output
                )
                for item in sorted(primary_box.rglob("*")):
                    if item.is_file():
                        rel = item.relative_to(primary_box)
                        target_file = dest_audio.parent / rel
                        target_file.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(item, target_file)
            for b_box, orig_b_path in winner["backend_targets"].values():
                if b_box.is_dir():
                    for item in sorted(b_box.rglob("*")):
                        if item.is_file():
                            rel = item.relative_to(b_box)
                            target_file = orig_b_path.parent / rel
                            target_file.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(item, target_file)
            trial_run_dir: Path = winner["trial_run_dir"]
            if trial_run_dir.is_dir():
                for item in sorted(trial_run_dir.rglob("*")):
                    if item.is_file():
                        rel = item.relative_to(trial_run_dir)
                        target_file = effective_run_dir / rel
                        target_file.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(item, target_file)
            _discard_trial(winner)

    effective_run_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = effective_run_dir / "inference_search_receipt.json"
    receipt_payload = result.as_dict()
    receipt_payload["backend"] = backend
    receipt_payload["proposal_mode"] = (
        str(config.eval.search_proposal_mode) if mode == "zero_order" else "independent"
    )
    receipt_payload["step_scale"] = (
        float(config.eval.search_step_scale) if mode == "zero_order" else None
    )
    if receipt_path.is_file():
        try:
            prior = json.loads(receipt_path.read_text(encoding="utf-8"))
            if isinstance(prior, dict):
                prev_list = list(prior.get("previous_runs", []))
                prev_list.append({k: v for k, v in prior.items() if k != "previous_runs"})
                receipt_payload["previous_runs"] = prev_list
        except (OSError, ValueError):
            pass

    tmp_receipt: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=effective_run_dir,
            prefix=".search-receipt-",
            delete=False,
        ) as handle:
            tmp_receipt = Path(handle.name)
            json.dump(receipt_payload, handle, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(tmp_receipt, receipt_path)
    finally:
        if tmp_receipt is not None:
            tmp_receipt.unlink(missing_ok=True)

    emit_run_event(
        managed,
        level="info",
        kind="inference_search",
        message=f"Completed {mode} inference search (best_index={result.best_index}, nfe={result.consumed_nfe}/{result.target_nfe_budget}).",
        payload={
            "mode": result.mode,
            "status": result.status,
            "best_index": result.best_index,
            "best_score": result.best_score,
            "consumed_nfe": result.consumed_nfe,
            "target_nfe_budget": result.target_nfe_budget,
            "nfe_parity": result.nfe_parity,
            "receipt_path": str(receipt_path),
        },
    )
