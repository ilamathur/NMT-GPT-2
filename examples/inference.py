"""Example: Generate text with fine-tuned GPT-2 models.

This script demonstrates how to load and use fine-tuned models
for text generation.
"""

import argparse
import os
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def generate_with_base_model(model_name: str, prompt: str, max_length: int = 100):
    """Generate text using the base GPT-2 model.

    Args:
        model_name: Model name (e.g., "gpt2", "gpt2-medium")
        prompt: Input text prompt
        max_length: Maximum generation length

    Returns:
        Generated text
    """
    print(f"Loading base model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )

    print(f"Generating from prompt: '{prompt}'")
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            do_sample=True,
            temperature=0.8,
            top_p=0.95,
            pad_token_id=tokenizer.pad_token_id,
        )

    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return generated_text


def generate_with_lora(
    base_model: str,
    lora_path: str,
    prompt: str,
    max_length: int = 100,
):
    """Generate text using a LoRA-fine-tuned model.

    Args:
        base_model: Base GPT-2 model name
        lora_path: Path to LoRA adapter
        prompt: Input text prompt
        max_length: Maximum generation length

    Returns:
        Generated text
    """
    print(f"Loading base model: {base_model}")
    print(f"Loading LoRA adapter from: {lora_path}")

    if not os.path.exists(lora_path):
        raise ValueError(f"LoRA path does not exist: {lora_path}")

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.pad_token = tokenizer.eos_token

    base_model_obj = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )

    # Load LoRA adapter
    model = PeftModel.from_pretrained(base_model_obj, lora_path)

    print(f"Generating from prompt: '{prompt}'")
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            do_sample=True,
            temperature=0.8,
            top_p=0.95,
            pad_token_id=tokenizer.pad_token_id,
        )

    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return generated_text


def generate_with_prompt_tuning(
    base_model: str,
    prompt_tuning_path: str,
    prompt: str,
    max_length: int = 100,
):
    """Generate text using a prompt-tuned model.

    Args:
        base_model: Base GPT-2 model name
        prompt_tuning_path: Path to prompt tuning adapter
        prompt: Input text prompt
        max_length: Maximum generation length

    Returns:
        Generated text
    """
    print(f"Loading base model: {base_model}")
    print(f"Loading prompt tuning adapter from: {prompt_tuning_path}")

    if not os.path.exists(prompt_tuning_path):
        raise ValueError(f"Prompt tuning path does not exist: {prompt_tuning_path}")

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.pad_token = tokenizer.eos_token

    base_model_obj = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )

    # Load prompt tuning adapter
    model = PeftModel.from_pretrained(base_model_obj, prompt_tuning_path)

    print(f"Generating from prompt: '{prompt}'")
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            do_sample=True,
            temperature=0.8,
            top_p=0.95,
            pad_token_id=tokenizer.pad_token_id,
        )

    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return generated_text


def main():
    parser = argparse.ArgumentParser(description="Generate text with fine-tuned GPT-2 models")

    parser.add_argument(
        "--model_type",
        type=str,
        default="base",
        choices=["base", "lora", "prompt_tuning"],
        help="Type of model to use",
    )

    parser.add_argument(
        "--base_model",
        type=str,
        default="gpt2",
        help="Base GPT-2 model name",
    )

    parser.add_argument(
        "--adapter_path",
        type=str,
        default=None,
        help="Path to LoRA or prompt tuning adapter",
    )

    parser.add_argument(
        "--prompt",
        type=str,
        default="Once upon a time",
        help="Input text prompt",
    )

    parser.add_argument(
        "--max_length",
        type=int,
        default=100,
        help="Maximum generation length",
    )

    args = parser.parse_args()

    print("=" * 60)
    print("GPT-2 Text Generation")
    print("=" * 60)
    print(f"Model type: {args.model_type}")
    print(f"Base model: {args.base_model}")
    print(f"Adapter path: {args.adapter_path}")
    print(f"Prompt: {args.prompt}")
    print(f"Max length: {args.max_length}")
    print("=" * 60)
    print()

    try:
        if args.model_type == "base":
            result = generate_with_base_model(args.base_model, args.prompt, args.max_length)
        elif args.model_type == "lora":
            if args.adapter_path is None:
                raise ValueError("--adapter_path is required for LoRA models")
            result = generate_with_lora(
                args.base_model, args.adapter_path, args.prompt, args.max_length
            )
        elif args.model_type == "prompt_tuning":
            if args.adapter_path is None:
                raise ValueError("--adapter_path is required for prompt tuning models")
            result = generate_with_prompt_tuning(
                args.base_model, args.adapter_path, args.prompt, args.max_length
            )
        else:
            raise ValueError(f"Unknown model type: {args.model_type}")

        print()
        print("=" * 60)
        print("Generated Text:")
        print("=" * 60)
        print(result)
        print("=" * 60)

    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()