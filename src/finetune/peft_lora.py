"""LoRA (Low-Rank Adaptation) fine-tuning for GPT-2.

This script demonstrates parameter-efficient fine-tuning using LoRA adapters.
LoRA updates only a small number of parameters (adapters) while keeping the
base model frozen, enabling fine-tuning with significantly less compute and memory.

Key benefits of LoRA:
- Train 10-100x fewer parameters than full fine-tuning
- Great for single-GPU or low-resource setups
- Easy to swap multiple LoRA adapters on the same base model
- Better stability and less overfitting on small datasets
"""

import os
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)
from transformers.trainer_utils import get_last_checkpoint

from src.data.build_dataset import (
    DatasetConfig,
    create_synthetic_dataset,
    load_raw_dataset,
    prepare_causal_lm_dataset,
    prepare_instruction_dataset,
    tokenize_causal_lm,
    tokenize_instruction_dataset,
)
from src.data.collators import CausalLMCollator, InstructionSFTCollator
from src.utils.config import get_config, ExperimentConfig
from src.utils.logging import setup_logger, log_system_info, log_config


def load_model_and_tokenizer(config: ExperimentConfig):
    """Load GPT-2 model and tokenizer.

    Args:
        config: Experiment configuration

    Returns:
        Model, tokenizer, and device
    """
    logger = setup_logger()

    logger.info(f"Loading model: {config.model.model_name_or_path}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        config.model.model_name_or_path,
        use_fast=config.model.use_fast_tokenizer,
    )

    # GPT-2 doesn't have a pad token, so we use the EOS token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        config.model.model_name_or_path,
        torch_dtype=torch.bfloat16 if config.training.bf16 else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )

    model_size = sum(p.numel() for p in model.parameters()) / 1e9
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6

    logger.info(f"Model size: {model_size:.2f}B parameters")
    logger.info(f"Trainable parameters (before LoRA): {trainable_params:.2f}M")

    return model, tokenizer


def apply_lora(model, config: ExperimentConfig):
    """Apply LoRA adapters to the model.

    Args:
        model: Base GPT-2 model
        config: Experiment configuration

    Returns:
        Model with LoRA adapters
    """
    logger = setup_logger()
    lora_cfg = config.lora

    logger.info("Applying LoRA adapters...")
    logger.info(f"  LoRA rank (r): {lora_cfg.r}")
    logger.info(f"  LoRA alpha: {lora_cfg.lora_alpha}")
    logger.info(f"  LoRA dropout: {lora_cfg.lora_dropout}")
    logger.info(f"  Target modules: {lora_cfg.target_modules}")

    # Configure LoRA
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_cfg.r,
        lora_alpha=lora_cfg.lora_alpha,
        lora_dropout=lora_cfg.lora_dropout,
        target_modules=list(lora_cfg.target_modules),
        bias=lora_cfg.lora_bias,
        inference_mode=False,  # Training mode
    )

    # Apply LoRA
    model = get_peft_model(model, peft_config)

    # Print parameter statistics
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    all_params = sum(p.numel() for p in model.parameters()) / 1e9
    percentage = trainable_params / (all_params * 1000) * 100

    logger.info("=" * 50)
    logger.info("LoRA Parameter Statistics")
    logger.info(f"  Total parameters: {all_params:.2f}B")
    logger.info(f"  Trainable parameters: {trainable_params:.2f}M")
    logger.info(f"  Percentage of parameters being trained: {percentage:.2f}%")
    logger.info("=" * 50)

    # Log trainable parameters
    model.print_trainable_parameters()

    return model


def prepare_dataset(config: ExperimentConfig, tokenizer):
    """Prepare dataset for training.

    Args:
        config: Experiment configuration
        tokenizer: GPT-2 tokenizer

    Returns:
        Dataset and data collator
    """
    logger = setup_logger()

    # Load dataset
    if config.data.use_synthetic:
        logger.info("Using synthetic dataset for testing")
        dataset = create_synthetic_dataset(
            mode=config.data.mode, num_samples=config.data.max_samples or 100
        )
    else:
        data_cfg = DatasetConfig(
            dataset_name=config.data.dataset_name,
            dataset_format=config.data.dataset_format,
            split="train",
            max_samples=config.data.max_samples,
        )
        dataset = load_raw_dataset(data_cfg)

    logger.info(f"Dataset size: {len(dataset)} examples")

    # Prepare based on mode
    if config.data.mode == "causal_lm":
        dataset = prepare_causal_lm_dataset(dataset, text_field=config.data.text_field)
        dataset = tokenize_causal_lm(
            dataset,
            tokenizer,
            max_length=config.data.max_length,
            text_field="text",
        )
        collator = CausalLMCollator(tokenizer=tokenizer)
    else:  # instruction mode
        dataset = prepare_instruction_dataset(
            dataset,
            prompt_field=config.data.prompt_field,
            response_field=config.data.response_field,
        )
        dataset = tokenize_instruction_dataset(
            dataset,
            tokenizer,
            max_length=config.data.max_length,
            special_tokens={"sep": "\n\n### Response:\n\n"},
        )
        collator = InstructionSFTCollator(tokenizer=tokenizer)

    return dataset, collator


def train_with_trainer(model, tokenizer, dataset, collator, config: ExperimentConfig):
    """Train model using Hugging Face Trainer.

    Args:
        model: LoRA-augmented model
        tokenizer: GPT-2 tokenizer
        dataset: Prepared dataset
        collator: Data collator
        config: Experiment configuration

    Returns:
        Trained model
    """
    logger = setup_logger()

    # Check for checkpoint
    last_checkpoint = None
    if os.path.isdir(config.training.output_dir):
        last_checkpoint = get_last_checkpoint(config.training.output_dir)
        if last_checkpoint is not None:
            logger.info(f"Resuming from checkpoint: {last_checkpoint}")

    # Training arguments
    training_args = TrainingArguments(
        output_dir=config.training.output_dir,
        num_train_epochs=config.training.num_train_epochs,
        per_device_train_batch_size=config.training.per_device_train_batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        learning_rate=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
        warmup_ratio=config.training.warmup_ratio,
        max_grad_norm=config.training.max_grad_norm,
        lr_scheduler_type=config.training.lr_scheduler_type,
        fp16=config.training.fp16,
        bf16=config.training.bf16 if torch.cuda.is_bf16_supported() else False,
        logging_steps=config.training.logging_steps,
        save_steps=config.training.save_steps,
        save_total_limit=3,
        eval_strategy="no",  # Set to 'steps' if you have eval data
        eval_steps=config.training.eval_steps if config.training.eval_steps else 500,
        report_to=["tensorboard"],
        logging_first_step=True,
        load_best_model_at_end=False,
        seed=config.training.seed,
        data_seed=config.training.seed,
        ddp_find_unused_parameters=False,
    )

    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collator,
        tokenizer=tokenizer,
    )

    logger.info("Starting training...")
    logger.info(f"Effective batch size: {training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps}")

    # Train
    trainer.train(resume_from_checkpoint=last_checkpoint)

    logger.info("Training completed!")
    logger.info(f"Model checkpoints saved to: {config.training.output_dir}")

    return trainer.model


def save_model(model, tokenizer, config: ExperimentConfig):
    """Save the trained LoRA model.

    Args:
        model: Trained model
        tokenizer: Tokenizer
        config: Experiment configuration
    """
    logger = setup_logger()

    # Save LoRA adapters
    adapter_save_path = os.path.join(config.training.output_dir, "lora_adapter")
    model.save_pretrained(adapter_save_path)
    tokenizer.save_pretrained(adapter_save_path)

    logger.info(f"LoRA adapters saved to: {adapter_save_path}")

    # Optionally merge and save full model
    if config.lora.merge_weights:
        logger.info("Merging LoRA weights into base model...")
        merged_model = model.merge_and_unload()

        merged_save_path = os.path.join(config.training.output_dir, "merged_model")
        merged_model.save_pretrained(merged_save_path)
        tokenizer.save_pretrained(merged_save_path)

        logger.info(f"Merged model saved to: {merged_save_path}")


def main():
    """Main training function."""
    # Load configuration
    config = get_config()

    # Setup logging
    log_file = os.path.join(config.training.output_dir, "training.log")
    logger = setup_logger(log_file=log_file)

    logger.info("=" * 70)
    logger.info("GPT-2 LoRA Fine-Tuning")
    logger.info("=" * 70)

    # Log system info and config
    log_system_info(logger)
    log_config(logger, config.__dict__)

    # Set seed for reproducibility
    torch.manual_seed(config.training.seed)

    # Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer(config)

    # Apply LoRA
    model = apply_lora(model, config)

    # Prepare dataset
    dataset, collator = prepare_dataset(config, tokenizer)

    # Train
    model = train_with_trainer(model, tokenizer, dataset, collator, config)

    # Save model
    save_model(model, tokenizer, config)

    logger.info("Training completed successfully!")


if __name__ == "__main__":
    main()