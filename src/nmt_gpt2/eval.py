"""Evaluation script for LoRA fine-tuned models."""

import os
import sys
import logging
from typing import Optional, Dict, Any
import argparse

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, set_seed
from accelerate import Accelerator

# Local imports
from nmt_gpt2.config import Config, EvalConfig
from nmt_gpt2.data import load_data, tokenize_dataset, DataCollatorForCausalLM
from nmt_gpt2.lora import load_lora_adapter, load_merged_model

# Setup logging
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Evaluate a LoRA fine-tuned model")

    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to model checkpoint (merged model or base model)",
    )
    parser.add_argument(
        "--adapter_path",
        type=str,
        default=None,
        help="Path to LoRA adapters (if using base model)",
    )
    parser.add_argument(
        "--data_file",
        type=str,
        default=None,
        help="Test data file for evaluation",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default=None,
        help="HuggingFace dataset name",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./outputs/eval",
        help="Output directory for results",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=512,
        help="Maximum sequence length",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Batch size",
    )
    parser.add_argument(
        "--merged",
        action="store_true",
        help="Model is already merged with LoRA adapters",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file",
    )

    return parser.parse_args()


def compute_perplexity(model, dataloader: DataLoader, accelerator: Accelerator) -> float:
    """
    Compute perplexity of the model on a dataset.

    Args:
        model: The model to evaluate
        dataloader: DataLoader for evaluation
        accelerator: Accelerator for distributed evaluation

    Returns:
        Perplexity score
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for batch in dataloader:
            outputs = model(**batch)
            loss = outputs.loss

            # Gather loss from all processes
            loss = accelerator.gather(loss.unsqueeze(0))

            # Count effective tokens (non-padding)
            labels = batch["labels"]
            mask = (labels != -100).float()
            num_tokens = accelerator.gather(mask.sum().unsqueeze(0))

            total_loss += (loss * num_tokens).sum().item()
            total_tokens += num_tokens.sum().item()

    # Calculate average perplexity
    avg_loss = total_loss / max(total_tokens, 1)
    perplexity = float(torch.exp(torch.tensor(avg_loss)))

    return perplexity


def compute_metrics(
    model,
    tokenizer,
    data_file: Optional[str] = None,
    dataset_name: Optional[str] = None,
    max_length: int = 512,
    batch_size: int = 8,
    num_samples: Optional[int] = None,
) -> Dict[str, float]:
    """
    Compute evaluation metrics on a dataset.

    Args:
        model: Model to evaluate
        tokenizer: Tokenizer
        data_file: Optional path to local data file
        dataset_name: Optional HuggingFace dataset name
        max_length: Maximum sequence length
        batch_size: Batch size for evaluation
        num_samples: Optional limit on number of samples

    Returns:
        Dictionary of metrics
    """
    accelerator = Accelerator()

    # Load datasets
    eval_config = EvalConfig(
        output_dir="./outputs/eval",
        max_length=max_length,
        batch_size=batch_size,
        num_samples=num_samples,
    )

    data_config = type("obj", (object,), {
        "train_file": "",
        "validation_file": "",
        "test_file": data_file or "",
        "dataset_name": dataset_name,
        "dataset_config": None,
        "max_length": max_length,
        "text_column": "text",
        "tokenizer_name_or_path": None,
        "pad_to_max_length": False,
        "preprocessing_num_workers": 4,
        "load_from_cache_file": True,
    })()

    # Determine which split to evaluate
    split = None
    if data_file:
        split = "train"  # Local file is loaded as train split
    else:
        split = "test" if dataset_name else None

    # Load and tokenize data
    try:
        from nmt_gpt2.data import load_data as load_data_fn
        raw_datasets = load_data_fn(type("obj", (object,), {"data": data_config})())

        if split and split not in raw_datasets:
            # Try validation split
            split = "validation" if "validation" in raw_datasets else list(raw_datasets.keys())[0]

        if num_samples and split:
            raw_datasets[split] = raw_datasets[split].select(range(min(num_samples, len(raw_datasets[split]))))

        tokenized_datasets = tokenize_dataset(
            raw_datasets[split] if split else raw_datasets,
            tokenizer,
            text_column=data_config.text_column,
            max_length=max_length,
            preprocessing_num_workers=data_config.preprocessing_num_workers,
            load_from_cache_file=data_config.load_from_cache_file,
        )
    except Exception as e:
        logger.warning(f"Could not load evaluation dataset: {e}")
        logger.warning("Skipping perplexity evaluation")
        return {}

    # Create dataloader
    data_collator = DataCollatorForCausalLM(tokenizer)

    tokenized_datasets = tokenized_datasets.remove_columns(
        [col for col in tokenized_datasets.column_names if col not in ["input_ids", "attention_mask"]]
    )

    tokenized_datasets = tokenized_datasets.add_column("labels", tokenized_datasets["input_ids"])

    dataloader = DataLoader(
        tokenized_datasets,
        batch_size=batch_size,
        collate_fn=data_collator,
        shuffle=False,
    )

    # Prepare for distributed evaluation
    model, dataloader = accelerator.prepare(model, dataloader)

    # Compute perplexity
    logger.info("Computing perplexity...")
    perplexity = compute_perplexity(model, dataloader, accelerator)

    metrics = {"perplexity": perplexity}

    return metrics


def main():
    """Main evaluation function."""
    args = parse_args()

    # Load configuration if provided
    config = None
    if args.config:
        config = Config.from_yaml(args.config)
    else:
        # Create default config
        config = Config()

    # Set seed
    set_seed(42)

    logger.info("=" * 80)
    logger.info("LoRA Fine-Tuning Evaluation")
    logger.info(f"Model path: {args.model_path}")
    if args.adapter_path:
        logger.info(f"Adapter path: {args.adapter_path}")
    logger.info("=" * 80)

    # Load tokenizer
    logger.info("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model
    logger.info("Loading model...")
    if args.merged:
        model = load_merged_model(args.model_path, config)
    else:
        model = load_lora_adapter(args.model_path, args.adapter_path, config)

    # Compute metrics
    metrics = compute_metrics(
        model,
        tokenizer,
        data_file=args.data_file,
        dataset_name=args.dataset_name,
        max_length=args.max_length,
        batch_size=args.batch_size,
    )

    # Print results
    logger.info("=" * 80)
    logger.info("Evaluation Results:")
    for metric_name, metric_value in metrics.items():
        logger.info(f"  {metric_name}: {metric_value:.4f}")
    logger.info("=" * 80)

    # Save results
    os.makedirs(args.output_dir, exist_ok=True)
    results_file = os.path.join(args.output_dir, "eval_results.txt")
    with open(results_file, "w") as f:
        for metric_name, metric_value in metrics.items():
            f.write(f"{metric_name}: {metric_value:.4f}\n")
    logger.info(f"Results saved to {results_file}")


if __name__ == "__main__":
    main()