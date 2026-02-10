"""
Main training script for LoRA fine-tuning of GPT-2 for NMT.
"""

import argparse
import logging
import os
import sys
from typing import Dict, Any

import torch
import evaluate
from datasets import DatasetDict
from transformers import (
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
)
import yaml

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.modeling import (
    load_tokenizer,
    load_base_model,
    create_lora_config,
    setup_lora_model,
    get_target_modules_for_architecture,
)
from src.data import load_nmt_dataset
from src.metrics import compute_metrics


logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Fine-tune GPT-2 with LoRA for Neural Machine Translation"
    )
    
    # Config file
    parser.add_argument(
        "--config",
        type=str,
        default="configs/lora_sft.yaml",
        help="Path to configuration YAML file",
    )
    
    # Model parameters
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default=None,
        help="Base model name or path (overrides config)",
    )
    
    # LoRA parameters - including Spreading Factor
    parser.add_argument(
        "--spreading_factor",
        "--r",
        type=int,
        default=None,
        help="LoRA rank / Spreading Factor (overrides config)",
    )
    
    parser.add_argument(
        "--lora_alpha",
        type=int,
        default=None,
        help="LoRA alpha parameter (overrides config)",
    )
    
    parser.add_argument(
        "--lora_dropout",
        type=float,
        default=None,
        help="LoRA dropout (overrides config)",
    )
    
    # Data parameters
    parser.add_argument(
        "--dataset_name",
        type=str,
        default=None,
        help="Dataset name (overrides config)",
    )
    
    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=None,
        help="Limit training samples for debugging (overrides config)",
    )
    
    # Training parameters
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory (overrides config)",
    )
    
    parser.add_argument(
        "--num_train_epochs",
        type=int,
        default=None,
        help="Number of training epochs (overrides config)",
    )
    
    parser.add_argument(
        "--per_device_train_batch_size",
        type=int,
        default=None,
        help="Per-device training batch size (overrides config)",
    )
    
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=None,
        help="Learning rate (overrides config)",
    )
    
    parser.add_argument(
        "--max_steps",
        type=int,
        default=-1,
        help="Maximum training steps (overrides config, set to -1 to use epochs)",
    )
    
    # Precision
    parser.add_argument(
        "--fp16",
        action="store_true",
        default=None,
        help="Use FP16 mixed precision",
    )
    
    parser.add_argument(
        "--bf16",
        action="store_true",
        default=None,
        help="Use BF16 mixed precision",
    )
    
    # Other
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed (overrides config)",
    )
    
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        default=None,
        help="Enable gradient checkpointing",
    )
    
    parser.add_argument(
        "--no_eval",
        action="store_true",
        help="Skip evaluation during training",
    )
    
    return parser.parse_args()


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    if not os.path.exists(config_path):
        logger.error(f"Config file not found: {config_path}")
        sys.exit(1)
    
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    return config


def merge_cli_args(config: Dict[str, Any], args) -> Dict[str, Any]:
    """Merge command line arguments into config."""
    # Model
    if args.model_name_or_path:
        config["model"]["base_model_name_or_path"] = args.model_name_or_path
    
    # LoRA - Spreading Factor
    if args.spreading_factor is not None:
        config["lora"]["r"] = args.spreading_factor
        logger.info(f"Spreading Factor (rank) set to: {args.spreading_factor}")
    
    if args.lora_alpha is not None:
        config["lora"]["lora_alpha"] = args.lora_alpha
    
    if args.lora_dropout is not None:
        config["lora"]["lora_dropout"] = args.lora_dropout
    
    # Data
    if args.dataset_name:
        config["data"]["dataset_name"] = args.dataset_name
    
    if args.max_train_samples:
        config["data"]["max_train_samples"] = args.max_train_samples
    
    # Training
    if args.output_dir:
        config["training"]["output_dir"] = args.output_dir
    
    if args.num_train_epochs:
        config["training"]["num_train_epochs"] = args.num_train_epochs
    
    if args.per_device_train_batch_size:
        config["training"]["per_device_train_batch_size"] = args.per_device_train_batch_size
    
    if args.learning_rate:
        config["training"]["learning_rate"] = args.learning_rate
    
    if args.max_steps != -1:
        config["training"]["max_steps"] = args.max_steps
    
    if args.seed:
        config["training"]["seed"] = args.seed
    
    # Precision
    if args.fp16:
        config["training"]["fp16"] = True
        config["training"]["bf16"] = False
    if args.bf16:
        config["training"]["bf16"] = True
        config["training"]["fp16"] = False
    
    # Gradient checkpointing
    if args.gradient_checkpointing:
        config["training"]["gradient_checkpointing"] = True
    
    # Evaluation
    if args.no_eval:
        config["training"]["do_eval"] = False
    
    return config


def main():
    """Main training function."""
    args = parse_args()
    
    # Load config
    config = load_config(args.config)
    logger.info(f"Loaded config from {args.config}")
    
    # Merge CLI arguments
    config = merge_cli_args(config, args)
    
    # Set seed
    seed = config["training"].get("seed", 42)
    torch.manual_seed(seed)
    
    # Load tokenizer
    tokenizer = load_tokenizer(
        model_name_or_path=config["model"]["base_model_name_or_path"],
        use_fast=config["model"].get("use_fast_tokenizer", True),
        trust_remote_code=config["model"].get("trust_remote_code", False),
    )
    logger.info(f"Tokenizer vocab size: {len(tokenizer)}")
    
    # Load dataset
    logger.info("Loading and processing dataset...")
    dataset, data_collator = load_nmt_dataset(tokenizer, config)
    logger.info("Dataset loaded successfully")
    
    # Load base model
    logger.info("Loading base model...")
    torch_dtype = None
    if config["training"]["fp16"]:
        torch_dtype = torch.float16
    elif config["training"]["bf16"]:
        torch_dtype = torch.bfloat16
    
    base_model = load_base_model(
        model_name_or_path=config["model"]["base_model_name_or_path"],
        trust_remote_code=config["model"].get("trust_remote_code", False),
        gradient_checkpointing=config["training"].get("gradient_checkpointing", False),
        torch_dtype=torch_dtype,
    )
    logger.info("Base model loaded successfully")
    
    # Create LoRA config
    model_name = config["model"]["base_model_name_or_path"]
    target_modules = config["lora"].get("target_modules")
    
    # Auto-detect target modules if not specified
    if target_modules is None:
        target_modules = get_target_modules_for_architecture(model_name)
        logger.info(f"Auto-detected target modules: {target_modules}")
    
    lora_config = create_lora_config(
        r=config["lora"]["r"],
        lora_alpha=config["lora"]["lora_alpha"],
        lora_dropout=config["lora"]["lora_dropout"],
        bias=config["lora"].get("bias", "none"),
        task_type=config["lora"]["task_type"],
        target_modules=target_modules,
        inference_mode=config["lora"].get("inference_mode", False),
        modules_to_save=config["lora"].get("modules_to_save", []),
    )
    
    # Apply LoRA to model
    model = setup_lora_model(
        base_model,
        lora_config,
        prepare_for_training=True,
    )
    
    # Create training arguments
    output_dir = config["training"]["output_dir"]
    os.makedirs(output_dir, exist_ok=True)
    
    training_args = TrainingArguments(
        output_dir=output_dir,
        overwrite_output_dir=config["training"].get("overwrite_output_dir", True),
        num_train_epochs=config["training"]["num_train_epochs"],
        max_steps=config["training"].get("max_steps", -1),
        per_device_train_batch_size=config["training"]["per_device_train_batch_size"],
        per_device_eval_batch_size=config["training"].get("per_device_eval_batch_size", 8),
        gradient_accumulation_steps=config["training"]["gradient_accumulation_steps"],
        learning_rate=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
        lr_scheduler_type=config["training"]["lr_scheduler_type"],
        warmup_ratio=config["training"]["warmup_ratio"],
        max_grad_norm=config["training"]["max_grad_norm"],
        fp16=config["training"]["fp16"],
        bf16=config["training"]["bf16"],
        logging_dir=config["training"].get("logging_dir", os.path.join(output_dir, "logs")),
        logging_steps=config["training"]["logging_steps"],
        evaluation_strategy="steps" if config["training"]["do_eval"] else "no",
        eval_steps=config["training"]["eval_steps"] if config["training"]["do_eval"] else None,
        save_strategy="steps",
        save_steps=config["training"]["save_steps"],
        save_total_limit=config["training"].get("save_total_limit", 3),
        load_best_model_at_end=config["training"].get("load_best_model_at_end", True) and config["training"]["do_eval"],
        metric_for_best_model=config["training"].get("metric_for_best_model", "eval_loss") if config["training"]["do_eval"] else None,
        greater_is_better=config["training"].get("greater_is_better", False) if config["training"]["do_eval"] else None,
        seed=config["training"]["seed"],
        dataloader_num_workers=config["training"].get("dataloader_num_workers", 4),
        label_names=config["training"].get("label_names", ["labels"]),
        remove_unused_columns=config["training"].get("remove_unused_columns", False),
        optim=config["training"].get("optim", "adamw_torch"),
        report_to=["tensorboard"],
    )
    
    # Create metrics function if enabled
    compute_metrics_fn = None
    if config["training"].get("compute_metrics", False) and config["training"]["do_eval"]:
        compute_metrics_fn = lambda eval_preds: compute_metrics(
            eval_preds,
            tokenizer,
            config["data"].get("target_lang", "fr"),
        )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset.get(config["data"]["train_split"]),
        eval_dataset=dataset.get(config["data"]["validation_split"]) if config["training"]["do_eval"] else None,
        data_collator=data_collator,
        compute_metrics=compute_metrics_fn,
    )
    
    # Add early stopping callback if enabled
    if config["training"].get("load_best_model_at_end", False):
        trainer.add_callback(EarlyStoppingCallback(early_stopping_patience=3))
    
    # Train
    logger.info("Starting training...")
    logger.info(f"Total training steps: {trainer.args.max_steps if trainer.args.max_steps > 0 else 'auto'}")
    
    train_result = trainer.train(
        resume_from_checkpoint=config["training"].get("resume_from_checkpoint", None)
    )
    
    # Save final model
    logger.info("Saving model and tokenizer...")
    trainer.save_model()
    tokenizer.save_pretrained(output_dir)
    
    # Save training metrics
    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()
    
    logger.info("Training complete!")
    logger.info(f"Model saved to: {output_dir}")
    logger.info(f"Final train loss: {metrics['train_loss']:.4f}")
    
    return metrics


if __name__ == "__main__":
    main()