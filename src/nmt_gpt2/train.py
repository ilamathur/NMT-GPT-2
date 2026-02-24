"""Training script for LoRA fine-tuning."""

import os
import sys
import logging
from typing import Optional
import argparse

import torch
from transformers import (
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

# Local imports
from nmt_gpt2.config import Config
from nmt_gpt2.data import prepare_dataloaders
from nmt_gpt2.lora import get_lora_model, save_lora_adapter

# Setup logging
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train a model with LoRA fine-tuning")

    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default=None,
        help="Model name or path (overrides config)",
    )
    parser.add_argument(
        "--train_file",
        type=str,
        default=None,
        help="Training data file (overrides config)",
    )
    parser.add_argument(
        "--validation_file",
        type=str,
        default=None,
        help="Validation data file (overrides config)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory (overrides config)",
    )

    return parser.parse_args()


def integrate_cli_config(config: Config, args: argparse.Namespace) -> Config:
    """Integrate CLI arguments into configuration."""
    updates = {}

    if args.model_name_or_path:
        updates["model"] = {"model_name_or_path": args.model_name_or_path}

    if args.train_file:
        updates["data"] = {"train_file": args.train_file}

    if args.validation_file:
        updates["data"] = {"validation_file": args.validation_file}

    if args.output_dir:
        updates["train"] = {"output_dir": args.output_dir}

    if updates:
        config.merge_with_dict(updates)

    return config


def main():
    """Main training function."""
    args = parse_args()

    # Load configuration
    if args.config:
        config = Config.from_yaml(args.config)
    else:
        config = Config()

    # Apply CLI overrides
    config = integrate_cli_config(config, args)

    # Set seed
    set_seed(config.train.seed)

    logger.info("=" * 80)
    logger.info("LoRA Fine-Tuning Configuration:")
    logger.info(str(config))
    logger.info("=" * 80)

    # Create output directory
    os.makedirs(config.train.output_dir, exist_ok=True)

    # Load tokenizer
    logger.info(f"Loading tokenizer from {config.data.tokenizer_name_or_path or config.model.model_name_or_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        config.data.tokenizer_name_or_path or config.model.model_name_or_path,
        trust_remote_code=config.model.trust_remote_code,
    )

    # Add pad token if not present (needed for causal LM)
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
            logger.info("Set pad_token = eos_token")
        else:
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})
            logger.info("Added [PAD] token")

    # Prepare datasets
    logger.info("Preparing datasets...")
    tokenized_datasets, data_collator = prepare_dataloaders(config, tokenizer)

    # Load model with LoRA
    logger.info(f"Loading model with LoRA from {config.model.model_name_or_path}")
    model = get_lora_model(
        config.model.model_name_or_path,
        config,
        tokenizer,
    )

    # Detect checkpoint resumption
    last_checkpoint = None
    if os.path.isdir(config.train.output_dir):
        last_checkpoint = get_last_checkpoint(config.train.output_dir)
        if last_checkpoint is not None:
            logger.info(f"Found checkpoint at {last_checkpoint}. Resuming training...")

    # Create training arguments
    training_args = TrainingArguments(
        output_dir=config.train.output_dir,
        num_train_epochs=config.train.num_train_epochs,
        per_device_train_batch_size=config.train.per_device_train_batch_size,
        per_device_eval_batch_size=config.train.per_device_eval_batch_size,
        gradient_accumulation_steps=config.train.gradient_accumulation_steps,
        learning_rate=config.train.learning_rate,
        weight_decay=config.train.weight_decay,
        lr_scheduler_type=config.train.lr_scheduler_type,
        warmup_steps=config.train.warmup_steps,
        warmup_ratio=config.train.warmup_ratio,
        logging_steps=config.train.logging_steps,
        save_steps=config.train.save_steps,
        eval_steps=config.train.eval_steps,
        save_total_limit=config.train.save_total_limit,
        seed=config.train.seed,
        fp16=config.train.fp16,
        bf16=config.train.bf16,
        max_grad_norm=config.train.max_grad_norm,
        dataloader_num_workers=config.train.dataloader_num_workers,
        report_to=config.train.report_to,
        run_name=config.train.run_name,
        local_rank=config.train.local_rank,
        deepspeed=config.train.deepspeed,
        save_strategy="steps" if config.train.eval_steps > 0 else "epoch",
        evaluation_strategy="steps" if config.train.eval_steps > 0 else "epoch",
        load_best_model_at_end=config.train.eval_steps > 0,
        remove_unused_columns=False,
    )

    # Initialize trainer
    logger.info("Initializing Trainer...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets.get("train"),
        eval_dataset=tokenized_datasets.get("validation"),
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    # Train
    logger.info("Starting training...")
    train_result = trainer.train(resume_from_checkpoint=last_checkpoint)

    # Log metrics
    logger.info("Training metrics:")
    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()

    # Save final model
    logger.info(f"Saving final adapter to {config.train.output_dir}")
    save_lora_adapter(
        model,
        config.train.output_dir,
        tokenizer,
        merge_and_save=config.lora.merge_and_save,
    )

    # Evaluate on validation set
    if "validation" in tokenized_datasets:
        logger.info("Evaluating on validation set...")
        eval_results = trainer.evaluate()
        logger.info("Validation metrics:")
        trainer.log_metrics("eval", eval_results)
        trainer.save_metrics("eval", eval_results)

    logger.info("Training completed! ✅")


if __name__ == "__main__":
    main()