"""Inference script for LoRA fine-tuned models."""

import os
import sys
import logging
from typing import Optional, List
import argparse

import torch
from transformers import AutoTokenizer, set_seed

# Local imports
from nmt_gpt2.config import Config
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
    parser = argparse.ArgumentParser(description="Run inference with a LoRA fine-tuned model")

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
        "--prompt",
        type=str,
        default=None,
        nargs="+",
        help="Prompt(s) for generation",
    )
    parser.add_argument(
        "--prompt_file",
        type=str,
        default=None,
        help="File containing prompts (one per line)",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=100,
        help="Maximum number of new tokens to generate",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.9,
        help="Top-p sampling threshold",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=50,
        help="Top-k sampling threshold",
    )
    parser.add_argument(
        "--num_return_sequences",
        type=int,
        default=1,
        help="Number of sequences to generate per prompt",
    )
    parser.add_argument(
        "--do_sample",
        action="store_true",
        default=True,
        help="Use sampling (if False, use greedy decoding)",
    )
    parser.add_argument(
        "--no_sample",
        action="store_true",
        help="禁用采样，使用贪婪解码 (disable sampling, use greedy decoding)",
    )
    parser.add_argument(
        "--repetition_penalty",
        type=float,
        default=1.0,
        help="Repetition penalty",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Batch size for generation",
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


def load_prompts(prompt_file: Optional[str] = None, prompts: Optional[List[str]] = None) -> List[str]:
    """
    Load prompts from file or use provided prompts.

    Args:
        prompt_file: Path to file containing prompts (one per line)
        prompts: List of prompt strings

    Returns:
        List of prompts
    """
    if prompt_file:
        with open(prompt_file, "r", encoding="utf-8") as f:
            prompts = [line.strip() for line in f if line.strip()]
    elif prompts is None:
        prompts = ["Once upon a time,"]

    return prompts


def generate(
    model,
    tokenizer,
    prompts: List[str],
    max_new_tokens: int = 100,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int = 50,
    num_return_sequences: int = 1,
    do_sample: bool = True,
    repetition_penalty: float = 1.0,
    batch_size: int = 4,
) -> List[str]:
    """
    Generate text for given prompts.

    Args:
        model: Model for generation
        tokenizer: Tokenizer
        prompts: List of prompt strings
        max_new_tokens: Maximum new tokens to generate
        temperature: Sampling temperature
        top_p: Top-p threshold
        top_k: Top-k threshold
        num_return_sequences: Number of sequences per prompt
        do_sample: Whether to use sampling
        repetition_penalty: Repetition penalty
        batch_size: Batch size

    Returns:
        List of generated texts
    """
    model.eval()

    all_outputs = []

    for i in range(0, len(prompts), batch_size):
        batch_prompts = prompts[i:i + batch_size]

        # Tokenize prompts
        inputs = tokenizer(
            batch_prompts,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        # Generate
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                num_return_sequences=num_return_sequences,
                do_sample=do_sample,
                repetition_penalty=repetition_penalty,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        # Decode
        batch_outputs = tokenizer.batch_decode(outputs, skip_special_tokens=True)

        # Separate prompt from generation
        for prompt, output in zip(batch_prompts, batch_outputs):
            # Remove the prompt from the output
            if output.startswith(prompt):
                generated = output[len(prompt):].strip()
            else:
                generated = output
            all_outputs.append(generated)

    return all_outputs


def main():
    """Main inference function."""
    args = parse_args()

    # Handle sampling flags
    do_sample = args.do_sample and not args.no_sample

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
    logger.info("LoRA Fine-Tuned Model Inference")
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

    # Load prompts
    prompts = load_prompts(args.prompt_file, args.prompt)

    logger.info(f"Loaded {len(prompts)} prompt(s)")

    # Generate
    logger.info("Generating...")
    outputs = generate(
        model,
        tokenizer,
        prompts,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        num_return_sequences=args.num_return_sequences,
        do_sample=do_sample,
        repetition_penalty=args.repetition_penalty,
        batch_size=args.batch_size,
    )

    # Print results
    logger.info("=" * 80)
    logger.info("Generated Text:")
    for i, (prompt, output) in enumerate(zip(prompts, outputs)):
        logger.info(f"\n[{i + 1}] Prompt: {prompt}")
        logger.info(f"    Output: {output}")
    logger.info("=" * 80)

    # Save results
    output_file = "inference_outputs.txt"
    with open(output_file, "w", encoding="utf-8") as f:
        for prompt, output in zip(prompts, outputs):
            f.write(f"Prompt: {prompt}\n")
            f.write(f"Output: {output}\n")
            f.write("-" * 80 + "\n")
    logger.info(f"Outputs saved to {output_file}")


if __name__ == "__main__":
    main()