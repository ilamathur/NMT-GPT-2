"""
Inference script for running translation with LoRA-adapted models.
"""

import argparse
import logging
import os
import sys
from typing import List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.modeling import load_tokenizer, load_model_with_lora


logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run inference with LoRA-adapted NMT model"
    )
    
    parser.add_argument(
        "--base_model",
        type=str,
        required=True,
        help="Base model name or path",
    )
    
    parser.add_argument(
        "--adapter_dir",
        type=str,
        required=True,
        help="Path to LoRA adapter directory",
    )
    
    parser.add_argument(
        "--source_texts",
        type=str,
        nargs="+",
        help="Source texts to translate (space-separated)",
    )
    
    parser.add_argument(
        "--source_file",
        type=str,
        help="File containing source texts (one per line)",
    )
    
    parser.add_argument(
        "--target_lang",
        type=str,
        default="fr",
        help="Target language code",
    )
    
    parser.add_argument(
        "--prompt_template",
        type=str,
        default="Translate {target_lang}:\n{source}\n",
        help="Template for translation prompt",
    )
    
    # Generation parameters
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
        help="Nucleus sampling parameter (top-p)",
    )
    
    parser.add_argument(
        "--top_k",
        type=int,
        default=50,
        help="Top-k sampling parameter",
    )
    
    parser.add_argument(
        "--do_sample",
        action="store_true",
        default=False,
        help="Use sampling (if False, use greedy decoding)",
    )
    
    parser.add_argument(
        "--num_beams",
        type=int,
        default=1,
        help="Number of beams for beam search",
    )
    
    parser.add_argument(
        "--repetition_penalty",
        type=float,
        default=1.0,
        help="Repetition penalty",
    )
    
    parser.add_argument(
        "--length_penalty",
        type=float,
        default=1.0,
        help="Length penalty for beam search",
    )
    
    # Output
    parser.add_argument(
        "--output_file",
        type=str,
        help="File to save translations",
    )
    
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to run on (auto, cuda, cpu)",
    )
    
    return parser.parse_args()


def load_source_texts(args) -> List[str]:
    """Load source texts from command line or file."""
    if args.source_texts:
        return args.source_texts
    elif args.source_file:
        with open(args.source_file, "r", encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]
    else:
        # Default examples for quick testing
        return [
            "Hello, how are you?",
            "The weather is beautiful today.",
            "I would like to translate this text.",
        ]


def translate(
    model,
    tokenizer,
    source_texts: List[str],
    target_lang: str,
    prompt_template: str,
    max_new_tokens: int = 100,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int = 50,
    do_sample: bool = False,
    num_beams: int = 1,
    repetition_penalty: float = 1.0,
    length_penalty: float = 1.0,
) -> List[str]:
    """
    Translate source texts using the model.
    
    Args:
        model: LoRA-adapted model
        tokenizer: Tokenizer
        source_texts: List of source texts to translate
        target_lang: Target language code
        prompt_template: Template for prompts
        max_new_tokens: Maximum new tokens to generate
        temperature: Sampling temperature
        top_p: Top-p sampling parameter
        top_k: Top-k sampling parameter
        do_sample: Whether to use sampling
        num_beams: Number of beams for beam search
        repetition_penalty: Repetition penalty
        length_penalty: Length penalty
    
    Returns:
        List of translations
    """
    translations = []
    
    for source in source_texts:
        # Format prompt
        prompt = prompt_template.format(
            source=source,
            target_lang=target_lang,
        )
        
        # Encode prompt
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(model.device)
        
        # Generate
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                do_sample=do_sample,
                num_beams=num_beams,
                repetition_penalty=repetition_penalty,
                length_penalty=length_penalty,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        
        # Decode output (only the generated part)
        generated_text = tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:],
            skip_special_tokens=True,
        )
        
        translations.append(generated_text.strip())
    
    return translations


def main():
    """Main inference function."""
    args = parse_args()
    
    # Set device
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    
    logger.info(f"Using device: {device}")
    
    # Load tokenizer
    logger.info(f"Loading tokenizer from {args.base_model}")
    tokenizer = load_tokenizer(args.base_model)
    
    # Load LoRA-adapted model
    logger.info(f"Loading base model from {args.base_model}")
    logger.info(f"Loading LoRA adapter from {args.adapter_dir}")
    
    torch_dtype = None
    if torch.cuda.is_available():
        torch_dtype = torch.float16
    
    model = load_model_with_lora(
        base_model_name_or_path=args.base_model,
        lora_adapter_path=args.adapter_dir,
        torch_dtype=torch_dtype,
    )
    
    model = model.to(device)
    model.eval()
    
    logger.info("Model loaded successfully")
    
    # Load source texts
    source_texts = load_source_texts(args)
    logger.info(f"Translating {len(source_texts)} texts")
    
    # Translate
    translations = translate(
        model=model,
        tokenizer=tokenizer,
        source_texts=source_texts,
        target_lang=args.target_lang,
        prompt_template=args.prompt_template,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        do_sample=args.do_sample,
        num_beams=args.num_beams,
        repetition_penalty=args.repetition_penalty,
        length_penalty=args.length_penalty,
    )
    
    # Print results
    logger.info("\n" + "="*80)
    logger.info("TRANSLATION RESULTS")
    logger.info("="*80)
    
    for i, (source, translation) in enumerate(zip(source_texts, translations), 1):
        print(f"\n--- Example {i} ---")
        print(f"Source:  {source}")
        print(f"Target:  {translation}")
    
    # Save to file if requested
    if args.output_file:
        with open(args.output_file, "w", encoding="utf-8") as f:
            for source, translation in zip(source_texts, translations):
                f.write(f"Source: {source}\n")
                f.write(f"Target: {translation}\n")
                f.write("\n")
        logger.info(f"\nTranslations saved to: {args.output_file}")


if __name__ == "__main__":
    main()