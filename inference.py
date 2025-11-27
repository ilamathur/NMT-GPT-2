#!/usr/bin/env python3
"""
Inference script for GPT-2 with LoRA on Neural Machine Translation.

Usage:
    python inference.py --checkpoint checkpoints/best_model --source "Hello, how are you?"
    python inference.py --checkpoint checkpoints/best_model --interactive
"""

import argparse
import sys
from pathlib import Path
import torch
from transformers import GPT2Tokenizer

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.models.gpt2_lora import GPT2LoRAForTranslation, GPT2LoRAConfig
from src.training.train import load_config


def translate(
    model,
    tokenizer,
    source_text: str,
    source_lang: str = "en",
    target_lang: str = "de",
    max_length: int = 128,
    num_beams: int = 4,
    temperature: float = 1.0,
    top_k: int = 50,
    top_p: float = 0.95,
) -> str:
    """
    Translate a source text to target language.

    Args:
        model: GPT-2 model with LoRA
        tokenizer: GPT-2 tokenizer
        source_text: Text to translate
        source_lang: Source language code
        target_lang: Target language code
        max_length: Maximum length of generated translation
        num_beams: Number of beams for beam search
        temperature: Sampling temperature
        top_k: Top-k sampling parameter
        top_p: Top-p (nucleus) sampling parameter

    Returns:
        Translated text
    """
    # Create prompt
    prompt = f"Translate {source_lang} to {target_lang}: {source_text} Translation: "

    # Tokenize
    input_ids = tokenizer.encode(prompt, return_tensors='pt')
    input_ids = input_ids.to(model.model.device)

    # Generate
    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_length=len(input_ids[0]) + max_length,
            num_beams=num_beams,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            do_sample=temperature > 0,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # Decode
    output_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    # Extract only the translation (after "Translation: ")
    if "Translation: " in output_text:
        translation = output_text.split("Translation: ", 1)[1].strip()
    else:
        translation = output_text

    return translation


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Translate text using GPT-2 with LoRA')

    parser.add_argument(
        '--checkpoint',
        type=str,
        required=True,
        help='Path to checkpoint directory'
    )

    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to configuration file (default: config.yaml)'
    )

    parser.add_argument(
        '--source',
        type=str,
        default=None,
        help='Source text to translate'
    )

    parser.add_argument(
        '--source-lang',
        type=str,
        default='en',
        help='Source language code (default: en)'
    )

    parser.add_argument(
        '--target-lang',
        type=str,
        default='de',
        help='Target language code (default: de)'
    )

    parser.add_argument(
        '--interactive',
        action='store_true',
        help='Run in interactive mode'
    )

    parser.add_argument(
        '--max-length',
        type=int,
        default=128,
        help='Maximum length of translation (default: 128)'
    )

    parser.add_argument(
        '--num-beams',
        type=int,
        default=4,
        help='Number of beams for beam search (default: 4)'
    )

    parser.add_argument(
        '--temperature',
        type=float,
        default=1.0,
        help='Sampling temperature (default: 1.0, set to 0 for greedy)'
    )

    parser.add_argument(
        '--merge-weights',
        action='store_true',
        help='Merge LoRA weights for faster inference'
    )

    return parser.parse_args()


def main():
    """Main inference function."""
    args = parse_args()

    # Load configuration
    print(f"Loading configuration from {args.config}...")
    config = load_config(args.config)

    # Initialize tokenizer
    model_name = config['model'].get('name', 'gpt2')
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Create LoRA config
    lora_config = GPT2LoRAConfig(
        r=config['lora']['rank'],
        lora_alpha=config['lora']['alpha'],
        lora_dropout=config['lora']['dropout'],
        target_modules=config['lora']['target_modules'],
        bias=config['lora']['bias'],
        merge_weights=config['lora']['merge_weights'],
    )

    # Initialize model
    print(f"Loading model from {args.checkpoint}...")
    model = GPT2LoRAForTranslation(
        model_name_or_path=model_name,
        lora_config=lora_config,
    )

    # Load LoRA weights
    checkpoint_path = Path(args.checkpoint) / 'lora_weights.pt'
    if checkpoint_path.exists():
        model.load_lora_weights(str(checkpoint_path))
    else:
        print(f"Warning: LoRA weights not found at {checkpoint_path}")
        print("Using base model without fine-tuning...")

    # Merge weights if requested (for faster inference)
    if args.merge_weights:
        print("Merging LoRA weights into base model...")
        model.merge_lora_weights()

    # Set to evaluation mode
    model.model.eval()

    print(f"\nModel loaded successfully!")
    print(f"Translating from {args.source_lang} to {args.target_lang}")
    print("-" * 60)

    # Interactive mode
    if args.interactive:
        print("\nInteractive translation mode. Type 'quit' or 'exit' to stop.")
        print("-" * 60)

        while True:
            try:
                source_text = input(f"\n{args.source_lang.upper()}: ").strip()

                if source_text.lower() in ['quit', 'exit', 'q']:
                    print("Goodbye!")
                    break

                if not source_text:
                    continue

                translation = translate(
                    model=model,
                    tokenizer=tokenizer,
                    source_text=source_text,
                    source_lang=args.source_lang,
                    target_lang=args.target_lang,
                    max_length=args.max_length,
                    num_beams=args.num_beams,
                    temperature=args.temperature,
                )

                print(f"{args.target_lang.upper()}: {translation}")

            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break

    # Single translation mode
    elif args.source:
        translation = translate(
            model=model,
            tokenizer=tokenizer,
            source_text=args.source,
            source_lang=args.source_lang,
            target_lang=args.target_lang,
            max_length=args.max_length,
            num_beams=args.num_beams,
            temperature=args.temperature,
        )

        print(f"\nSource ({args.source_lang}): {args.source}")
        print(f"Translation ({args.target_lang}): {translation}")

    else:
        print("Error: Please provide either --source or --interactive flag")
        sys.exit(1)


if __name__ == '__main__':
    main()
