from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from arrietty.training.muse_token_cache import DEFAULT_TRANSFORM_REVISION, TokenCache, read_messages_snapshot


class MessagesDataset:
    def __init__(
        self, path: Path, tokenizer, max_length: int, *, cache_dir: Path | None = None,
        reuse: bool = True, rebuild: bool = False, tokenizer_revision: str | None = None,
        transform_revision: str = DEFAULT_TRANSFORM_REVISION,
    ) -> None:
        import torch

        source, formatted = read_messages_snapshot(Path(path), tokenizer)
        cache = TokenCache(
            cache_dir, source, formatted, tokenizer, max_length,
            tokenizer_revision=tokenizer_revision, transform_revision=transform_revision,
        )
        examples = cache.lookup() if reuse and not rebuild else None
        if examples is None:
            if rebuild:
                cache.skip_lookup('rebuild requested')
            elif not reuse:
                cache.skip_lookup('reuse disabled')
            examples = []
            for text in formatted:
                encoded = tokenizer(text, truncation=True, max_length=max_length, add_special_tokens=False)
                ids = encoded['input_ids']
                if type(ids) is not list:
                    raise ValueError('Muse tokenizer input_ids must be a list of integer token IDs')
                examples.append({'input_ids': ids, 'attention_mask': [1] * len(ids), 'labels': ids.copy()})
            cache.store(examples, tokenizer)
        self.examples = examples
        self.torch = torch
        self.cache_report = cache.report

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, object]:
        return {name: self.torch.tensor(value, dtype=self.torch.long) for name, value in self.examples[index].items()}


def _log_dataset_cache(split: str, dataset: MessagesDataset) -> None:
    report = dataset.cache_report
    summary = {
        'dataset': split, 'product': report['product'], 'decision': report['decision'],
        'status': report['status'], 'payload_integrity': report['payload_integrity']['status'],
        'expected_schema': report['expected_schema']['status'], 'input_binding': report['input_binding']['status'],
        'tokenizer_behavior': report['tokenizer_behavior']['status'], 'tokenizer_revision': report['tokenizer_revision'],
        'transform_revision': report['transform']['revision'],
        'loaded_object_provenance': report['loaded_object_provenance']['status'],
        'candidate': report['candidate'], 'published': report['published'],
        'attempted_generation': report['attempted_generation'],
        'rejection_reason': report['rejection_reason'], 'bypass_reason': report['bypass_reason'],
    }
    print('[muse-token-cache] ' + json.dumps(summary, sort_keys=True, separators=(',', ':')), flush=True)


def should_save_epoch(epoch: int, save_every: int) -> bool:
    return save_every > 0 and epoch > 0 and epoch % save_every == 0


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Train a Muse LoRA with Transformers and PEFT.")
    result.add_argument("--model", required=True)
    result.add_argument("--train-jsonl", type=Path, required=True)
    result.add_argument("--validation-jsonl", type=Path)
    result.add_argument("--output-dir", required=True)
    result.add_argument("--target-modules", nargs="+", required=True)
    result.add_argument("--rank", type=int, required=True)
    result.add_argument("--alpha", type=int, required=True)
    result.add_argument("--dropout", type=float, required=True)
    result.add_argument("--epochs", type=float, required=True)
    result.add_argument("--learning-rate", type=float, required=True)
    result.add_argument("--weight-decay", type=float, required=True)
    result.add_argument("--max-grad-norm", type=float, required=True)
    result.add_argument("--batch-size", type=int, required=True)
    result.add_argument("--gradient-accumulation", type=int, required=True)
    result.add_argument("--warmup-steps", type=int, required=True)
    result.add_argument("--scheduler-type", choices=["cosine", "linear", "constant"], required=True)
    result.add_argument("--logging-steps", type=int, required=True)
    result.add_argument("--save-every", type=int, required=True)
    result.add_argument("--workers", type=int, required=True)
    result.add_argument("--max-length", type=int, required=True)
    result.add_argument("--precision", choices=["bf16", "fp16", "fp32"], required=True)
    result.add_argument("--gradient-checkpointing", action="store_true")
    result.add_argument("--resume-from-checkpoint")
    result.add_argument("--quantization-mode", choices=["none", "int8", "nf4", "convrot8"], default="none")
    result.add_argument("--quantize-frozen-only", action="store_true")
    result.add_argument("--quantization-fail-if-unsupported", action="store_true")
    result.add_argument("--block-swap-count", type=int, default=0)
    result.add_argument("--block-swap-resident-blocks", type=int, default=-1)
    result.add_argument("--block-swap-resident-fraction", type=float, default=1.0)
    result.add_argument("--no-block-swap-pin-memory", action="store_true")
    result.add_argument("--block-swap-warn-if-unsupported", action="store_true")
    result.add_argument("--precompute-inputs", action="store_true")
    result.add_argument("--precompute-cache-dir", type=Path)
    result.add_argument("--precompute-reuse", action="store_true")
    result.add_argument("--precompute-rebuild", action="store_true")
    return result


def main() -> None:
    args = parser().parse_args()
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainerCallback, TrainingArguments

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=False, local_files_only=True,
        torch_dtype={"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.precision],
    )
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
        target_modules=args.target_modules, task_type="CAUSAL_LM", bias="none",
    ))
    sessions = []
    if args.quantization_mode != "none":
        from arrietty.training.model_optimization import optimize_loaded_model

        quantization = SimpleNamespace(trainer=SimpleNamespace(
            quantization_mode=args.quantization_mode, quantize_frozen_only=args.quantize_frozen_only,
            quantization_fail_if_unsupported=args.quantization_fail_if_unsupported, gradient_checkpointing=False,
        ))
        sessions.append(optimize_loaded_model(
            model, quantization,
            device=torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu"),
            mode="train", log_event=lambda _level, kind, message, _payload: print(f"[{kind}] {message}", flush=True),
        ))
    try:
        if args.gradient_checkpointing:
            model.enable_input_require_grads()
        cache_dir = args.precompute_cache_dir if args.precompute_inputs else None
        train_data = MessagesDataset(
            args.train_jsonl, tokenizer, args.max_length, cache_dir=cache_dir,
            reuse=args.precompute_reuse, rebuild=args.precompute_rebuild,
        )
        _log_dataset_cache('train', train_data)
        eval_data = MessagesDataset(
            args.validation_jsonl, tokenizer, args.max_length,
            cache_dir=(cache_dir / "validation") if cache_dir else None,
            reuse=args.precompute_reuse, rebuild=args.precompute_rebuild,
        ) if args.validation_jsonl else None
        if eval_data is not None:
            _log_dataset_cache('validation', eval_data)
        training_args = TrainingArguments(
            output_dir=args.output_dir, num_train_epochs=args.epochs, learning_rate=args.learning_rate,
            weight_decay=args.weight_decay, max_grad_norm=args.max_grad_norm, lr_scheduler_type=args.scheduler_type,
            per_device_train_batch_size=args.batch_size, gradient_accumulation_steps=args.gradient_accumulation,
            warmup_steps=args.warmup_steps, logging_steps=args.logging_steps,
            save_strategy="epoch" if args.save_every > 0 else "no",
            eval_strategy="epoch" if eval_data else "no", report_to=["tensorboard"],
            dataloader_num_workers=args.workers, bf16=args.precision == "bf16", fp16=args.precision == "fp16",
            gradient_checkpointing=args.gradient_checkpointing, remove_unused_columns=False,
        )
        collator = DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100)
        class SaveIntervalCallback(TrainerCallback):
            def on_epoch_end(self, _args, state, control, **_kwargs):
                epoch = int(round(float(state.epoch or 0)))
                if not should_save_epoch(epoch, args.save_every):
                    control.should_save = False
                return control

        class OptimizationCallback(TrainerCallback):
            def on_train_begin(self, _args, _state, _control, **_kwargs):
                from arrietty.training.model_optimization import optimize_loaded_model

                # Trainer has already configured checkpointing and placed the model.
                options = SimpleNamespace(
                    quantization_mode="none", gradient_checkpointing=False,
                    block_swap_count=args.block_swap_count,
                    block_swap_resident_blocks=args.block_swap_resident_blocks,
                    block_swap_resident_fraction=args.block_swap_resident_fraction,
                    block_swap_pin_memory=not args.no_block_swap_pin_memory,
                    block_swap_fail_if_unsupported=not args.block_swap_warn_if_unsupported,
                )
                sessions.append(optimize_loaded_model(
                    model, SimpleNamespace(trainer=options), device=next(model.parameters()).device, mode="train",
                ))

        callbacks = [OptimizationCallback()]
        if args.save_every > 1:
            callbacks.append(SaveIntervalCallback())
        trainer = Trainer(
            model=model, args=training_args, train_dataset=train_data,
            eval_dataset=eval_data, data_collator=collator,
            callbacks=callbacks,
        )
        trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
        model.save_pretrained(Path(args.output_dir) / "final_adapter", safe_serialization=True)
        tokenizer.save_pretrained(Path(args.output_dir) / "final_adapter")
    finally:
        for session in reversed(sessions):
            session.close()


if __name__ == "__main__":
    main()
