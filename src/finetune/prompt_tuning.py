"""Prompt Tuning and Prefix Tuning for GPT-2.

This script demonstrates parameter-efficient fine-tuning using prompt tuning,
which learns continuous virtual tokens (soft prompts) instead of updating model weights.

Key benefits of prompt tuning:
- Updates ONLY the prompt embeddings (no model weight changes)
- Extremely parameter-efficient (only thousands of parameters)
- Easy to share and swap prompts for different tasks
- Great for few-shot adaptation

Note: GPT-2 support in PEFT may vary. This script handles prompt tuning
using the PEFT library's prompt tuning capabilities.
"""

import os
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataclasses import dataclass
from typing import Dict, Optional

import torch
from peft import (
    PromptTuningConfig,
    PromptTuningInit,
    TaskType,
    get_peft_model,
)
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
from src.data.collators import CausalLMCollator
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
    logger.info(f"Model size: {model_size:.2f}B parameters")

    return model, tokenizer


def apply_prompt_tuning(model, config: ExperimentConfig):
    """Apply prompt tuning to the model.

    Args:
        model: Base GPT-2 model
        config: Experiment configuration

    Returns:
        Model with prompt tuning
    """
    logger = setup_logger()
    pt_cfg = config.prompt_tuning

    logger.info("Applying prompt tuning...")
    logger.info(f"  Number of virtual tokens: {pt_cfg.num_virtual_tokens}")
    logger.info(f"  Initialization: {pt_cfg.prompt_tuning_init}")

    # Configure prompt tuning
    peft_config = PromptTuningConfig(
        task_type=TaskType.CAUSAL_LM,
        prompt_tuning_init=PromptTuningInit.TEXT if pt_cfg.prompt_tuning_init == "text" else PromptTuningInit.RANDOM,
        prompt_tuning_init_text=pt_cfg.prompt_tuning_init_text,
        num_virtual_tokens=pt_cfg.num_virtual_tokens,
        tokenizer_name_or_path=config.model.model_name_or_path,
    )

    # Apply prompt tuning
    model = get_peft_model(model, peft_config)

    # Print parameter statistics
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e3
    all_params = sum(p.numel() for p in model.parameters()) / 1e9
    percentage = trainable_params / (all_params * 1e6) * 100

    logger.info("=" * 50)
    logger.info("Prompt Tuning Parameter Statistics")
    logger.info(f"  Total parameters: {all_params:.2f}B")
    logger.info(f"  Trainable parameters: {trainable_params:.2f}K")
    logger.info(f"  Percentage of parameters being trained: {percentage:.6f}%")
    logger.info("=" * 50)

    model.print_trainable_parameters()

    return model


def prepare_dataset(config: ExperimentConfig, tokenizer):
    """Prepare dataset for training.

    Note: Prompt tuning works best with causal LM mode since we're learning
    task-specific prompts to guide the model's generation.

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

    # For prompt tuning, we typically use causal LM mode
    if config.data.mode == "instruction":
        # Convert instruction format to plain text for prompt tuning
        # The "prompt" (virtual tokens) will learn to extract/understand this
        dataset = prepare_instruction_dataset(
            dataset,
            prompt_field=config.data.prompt_field,
            response_field=config.data.response_field,
        )
        # Convert to plain text format
        texts = [
            f"Question: {p}\nAnswer: {r}"
            for p, r in zip(dataset["prompt"], dataset["response"])
        ]
        dataset = dataset.remove_columns(["prompt", "response"])
        dataset = dataset.add_column("text", texts)
        dataset = tokenize_causal_lm(
            dataset,
            tokenizer,
            max_length=config.data.max_length,
            text_field="text",
        )
    else:  # causal_lm mode
        dataset = prepare_causal_lm_dataset(dataset, text_field=config.data.text_field)
        dataset = tokenize_causal_lm(
            dataset,
            tokenizer,
            max_length=config.data.max_length,
            text_field="text",
        )

    collator = CausalLMCollator(tokenizer=tokenizer)

    return dataset, collator


def train_with_trainer(model, tokenizer, dataset, collator, config: ExperimentConfig):
    """Train prompt tuning model using Hugging Face Trainer.

    Args:
        model: Prompt-tuned model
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
        eval_strategy="no",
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

    logger.info("Starting prompt tuning training...")
    logger.info(f"Effective batch size: {training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps}")

    # Train
    trainer.train(resume_from_checkpoint=last_checkpoint)

    logger.info("Training completed!")
    logger.info(f"Model checkpoints saved to: {config.training.output_dir}")

    return trainer.model


def save_model(model, tokenizer, config: ExperimentConfig):
    """Save the prompt-tuned model.

    Args:
        model: Trained model
        tokenizer: Tokenizer
        config: Experiment configuration
    """
    logger = setup_logger()

    # Save prompt adapters
    adapter_save_path = os.path.join(config.training.output_dir, "prompt_adapter")
    model.save_pretrained(adapter_save_path)
    tokenizer.save_pretrained(adapter_save_path)

    logger.info(f"Prompt adapter saved to: {adapter_save_path}")

    # Note: Prompt tuning shouldn't be merged with the base model
    # The virtual tokens are separate from model weights


def main():
    """Main training function."""
    # Load configuration
    config = get_config()

    # Force prompt tuning mode
    config.prompt_tuning.use_prompt_tuning = True

    # Ensure causal LM mode for prompt tuning
    if config.data.mode == "instruction":
        print("Note: Converting instruction data to causal LM format for prompt tuning")

    # Setup logging
    log_file = os.path.join(config.training.output_dir, "training.log")
    logger = setup_logger(log_file=log_file)

    logger.info("=" * 70)
    logger.info("GPT-2 Prompt Tuning")
    logger.info("=" * 70)

    # Log system info and config
    log_system_info(logger)
    log_config(logger, config.__dict__)

    # Set seed for reproducibility
    torch.manual_seed(config.training.seed)

    # Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer(config)

    # Apply prompt tuning
    model = apply_prompt_tuning(model, config)

    # Prepare dataset
    dataset, collator = prepare_dataset(config, tokenizer)

    # Train
    model = train_with_trainer(model, tokenizer, dataset, collator, config)

    # Save model
    save_model(model, tokenizer, config)

    logger.info("Prompt tuning completed successfully!")


if __name__ == "__main__":
    main()