from __future__ import annotations

import argparse
import logging
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, default_data_collator

from arrietty.training import yue_helpers


logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
_GLOBAL_TOKENIZER = None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Arrietty YuE LoRA trainer")
    parser.add_argument("--vendor-repo", required=True)
    parser.add_argument("--model-name-or-path", required=True)
    parser.add_argument("--tokenizer-model", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--data-cache-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seq-length", type=int, default=8192)
    parser.add_argument("--split", default="900,50,50")
    parser.add_argument("--train-iters", type=int, default=150)
    parser.add_argument("--optim", default="adamw")
    parser.add_argument("--lr-scheduler-type", default="cosine")
    parser.add_argument("--num-train-epochs", type=int, default=8)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--dataloader-num-workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1.0e-4)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=10)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.1)
    parser.add_argument("--lora-target-modules", nargs="+", default=["q_proj", "k_proj", "v_proj", "o_proj"])
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--run-name", default="yue-finetune")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-path", nargs="+", required=True)
    parser.add_argument("--reset-position-ids", action="store_true", default=False)
    parser.add_argument("--reset-attention-mask", action="store_true", default=False)
    parser.add_argument("--eod-mask-loss", action="store_true", default=False)
    parser.add_argument("--enable-shuffle", action="store_true", default=False)
    parser.add_argument("--bf16", action="store_true", default=False)
    parser.add_argument("--fp16", action="store_true", default=False)
    parser.add_argument("--gradient-checkpointing", action="store_true", default=False)
    parser.add_argument("--use-wandb", action="store_true", default=False)
    parser.add_argument("--wandb-project", default="YuE-finetune")
    return parser


def _bootstrap_vendor(vendor_repo: Path) -> None:
    vendor_text = str(vendor_repo)
    if vendor_text not in sys.path:
        sys.path.insert(0, vendor_text)
    sys.modules["core.datasets.helpers"] = yue_helpers


def _is_main_process() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


def _setup_single_rank_dist() -> None:
    if dist.is_initialized():
        return
    if os.name == "nt":
        rendezvous = Path(tempfile.gettempdir()) / "arrietty-yue-dist"
        rendezvous.mkdir(parents=True, exist_ok=True)
        init_path = rendezvous / "init"
        if init_path.exists():
            init_path.unlink()
        init_method = init_path.resolve().as_uri()
    else:
        init_path = Path(tempfile.mkdtemp(prefix="arrietty-yue-dist-")) / "init"
        init_method = init_path.as_uri()
    dist.init_process_group(backend="gloo", rank=0, world_size=1, init_method=init_method)


def _build_vendor_args(args: argparse.Namespace) -> SimpleNamespace:
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    global_batch_size = max(world_size * args.per_device_train_batch_size, 1)
    return SimpleNamespace(
        seed=args.seed,
        seq_length=args.seq_length,
        data_path=args.data_path,
        train_data_path=None,
        valid_data_path=None,
        test_data_path=None,
        split=args.split,
        data_cache_path=args.data_cache_path,
        retro_return_doc_ids=False,
        reset_position_ids=args.reset_position_ids,
        reset_attention_mask=args.reset_attention_mask,
        eod_mask_loss=args.eod_mask_loss,
        enable_shuffle=args.enable_shuffle,
        train_samples=None,
        train_iters=args.train_iters,
        global_batch_size=global_batch_size,
        eval_interval=max(args.save_steps, 1),
        eval_iters=1,
        model_name_or_path=args.model_name_or_path,
        model_max_length=args.seq_length,
        cache_dir=args.cache_dir,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_target_modules=args.lora_target_modules,
        lora_dropout=args.lora_dropout,
        fp16=args.fp16,
        bf16=args.bf16,
    )


def _build_tokenizer(args: SimpleNamespace):
    global _GLOBAL_TOKENIZER
    logger.info("Loading tokenizer from %s", args.model_name_or_path)
    _GLOBAL_TOKENIZER = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        model_max_length=args.model_max_length,
        padding_side="right",
        cache_dir=args.cache_dir,
    )
    return _GLOBAL_TOKENIZER


def _core_gpt_dataset_config_from_args(args: SimpleNamespace):
    from core.datasets.gpt_dataset import GPTDatasetConfig

    eod_id = _GLOBAL_TOKENIZER.convert_tokens_to_ids("<EOD>")
    if eod_id is None or eod_id < 0:
        raise RuntimeError("YuE tokenizer does not expose an <EOD> token.")
    return GPTDatasetConfig(
        is_built_on_rank=lambda: True,
        random_seed=args.seed,
        sequence_length=args.seq_length,
        blend=args.data_path,
        blend_per_split=[args.train_data_path, args.valid_data_path, args.test_data_path],
        split=args.split,
        path_to_cache=args.data_cache_path,
        return_document_ids=args.retro_return_doc_ids,
        reset_position_ids=args.reset_position_ids,
        reset_attention_mask=args.reset_attention_mask,
        eod_mask_loss=args.eod_mask_loss,
        eod_id=eod_id,
        enable_shuffle=args.enable_shuffle,
    )


def _build_train_valid_test_datasets(args: SimpleNamespace):
    from core.datasets.blended_megatron_dataset_builder import BlendedMegatronDatasetBuilder
    from core.datasets.gpt_dataset import GPTDataset

    train_samples = args.train_iters * args.global_batch_size
    eval_iters = (args.train_iters // max(args.eval_interval, 1) + 1) * args.eval_iters
    test_iters = args.eval_iters
    num_samples = [
        train_samples,
        eval_iters * args.global_batch_size,
        test_iters * args.global_batch_size,
    ]
    builder = BlendedMegatronDatasetBuilder(
        GPTDataset,
        num_samples,
        _core_gpt_dataset_config_from_args(args),
    )
    return builder.build()


def _create_model(args: SimpleNamespace):
    params_dtype = torch.float
    if args.fp16:
        params_dtype = torch.float16
    if args.bf16:
        params_dtype = torch.bfloat16
    logger.info("Loading YuE base model from %s", args.model_name_or_path)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=params_dtype,
        cache_dir=args.cache_dir,
    )
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=args.lora_target_modules,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    model.print_trainable_parameters()
    return model


def main() -> None:
    args = build_parser().parse_args()
    vendor_repo = Path(args.vendor_repo).resolve()
    tokenizer_model = Path(args.tokenizer_model).resolve()
    if not vendor_repo.exists():
        raise FileNotFoundError(f"YuE vendor repo does not exist: {vendor_repo}")
    if not tokenizer_model.exists():
        raise FileNotFoundError(f"YuE tokenizer model does not exist: {tokenizer_model}")

    _bootstrap_vendor(vendor_repo)
    _setup_single_rank_dist()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    vendor_args = _build_vendor_args(args)
    _build_tokenizer(vendor_args)
    train_ds, valid_ds, _ = _build_train_valid_test_datasets(vendor_args)
    if train_ds is None:
        raise RuntimeError("YuE training dataset build returned None.")

    model = _create_model(vendor_args)
    report_to = ["wandb"] if args.use_wandb else []
    optim_map = {
        "adamw": "adamw_torch",
        "adamw8bit": "adamw_bnb_8bit",
        "adafactor": "adafactor",
    }
    scheduler_map = {
        "cosine": "cosine",
        "cosine_restarts": "cosine_with_restarts",
        "linear": "linear",
        "constant": "constant",
        "constant_with_warmup": "constant_with_warmup",
    }
    if args.optim not in optim_map:
        raise RuntimeError(f"Unsupported optimizer for YuE trainer bridge: {args.optim}")
    if args.lr_scheduler_type not in scheduler_map:
        raise RuntimeError(f"Unsupported scheduler for YuE trainer bridge: {args.lr_scheduler_type}")
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        max_grad_norm=args.max_grad_norm,
        optim=optim_map[args.optim],
        lr_scheduler_type=scheduler_map[args.lr_scheduler_type],
        logging_steps=max(args.logging_steps, 1),
        save_steps=max(args.save_steps, 1),
        save_strategy="steps",
        logging_strategy="steps",
        evaluation_strategy="no" if valid_ds is None else "steps",
        eval_steps=max(args.save_steps, 1),
        bf16=args.bf16,
        fp16=args.fp16,
        gradient_checkpointing=args.gradient_checkpointing,
        report_to=report_to,
        run_name=args.run_name,
        dataloader_num_workers=max(args.dataloader_num_workers, 0),
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        tokenizer=_GLOBAL_TOKENIZER,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        data_collator=default_data_collator,
    )

    if _is_main_process():
        logger.info("Starting YuE training")
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint or None)
    if _is_main_process():
        logger.info("Saving YuE model to %s", args.output_dir)
        trainer.save_model(args.output_dir)
        _GLOBAL_TOKENIZER.save_pretrained(args.output_dir)
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
