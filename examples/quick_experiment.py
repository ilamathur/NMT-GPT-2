"""Quick experiment script for comparing different fine-tuning approaches.

This script trains GPT-2 with different PEFT methods on a tiny synthetic dataset
and compares the number of trainable parameters and training behavior.
"""


import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import (
    LoraConfig,
    PromptTuningConfig,
    PromptTuningInit,
    TaskType,
    get_peft_model,
)

from src.data.build_dataset import create_synthetic_dataset, prepare_causal_lm_dataset, tokenize_causal_lm
from src.data.collators import CausalLMCollator


def count_parameters(model):
    """Count total and trainable parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def train_step(model, batch, optimizer, device):
    """Single training step."""
    model.train()
    optimizer.zero_grad()

    outputs = model(
        input_ids=batch["input_ids"].to(device),
        attention_mask=batch["attention_mask"].to(device),
        labels=batch["labels"].to(device),
    )

    loss = outputs.loss
    loss.backward()
    optimizer.step()

    return loss.item()


def main():
    print("=" * 70)
    print("GPT-2 PEFT Comparison: Quick Experiment")
    print("=" * 70)
    print()

    # Configuration
    Model_NAME = "gpt2"
    NUM_SAMPLES = 50
    BATCH_SIZE = 4
    MAX_LENGTH = 64
    NUM_STEPS = 5

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print()

    # Load tokenizer and create dataset
    print("Loading tokenizer and creating dataset...")
    tokenizer = AutoTokenizer.from_pretrained(Model_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    dataset = create_synthetic_dataset(mode="causal_lm", num_samples=NUM_SAMPLES)
    dataset = prepare_causal_lm_dataset(dataset)
    dataset = tokenize_causal_lm(dataset, tokenizer, max_length=MAX_LENGTH)

    collator = CausalLMCollator(tokenizer=tokenizer)

    # Prepare batches
    batch = [dataset[i] for i in range(min(BATCH_SIZE, len(dataset)))]
    batch = collator(batch)

    # ========== Test 1: Base Model (Full Fine-Tuning) ==========
    print("=" * 70)
    print("Test 1: Base Model (All Parameters Trainable)")
    print("=" * 70)

    model_base = AutoModelForCausalLM.from_pretrained(Model_NAME)
    total_params, trainable_params = count_parameters(model_base)

    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Percentage: {100 * trainable_params / total_params:.2f}%")
    print()

    optimizer = torch.optim.AdamW(model_base.parameters(), lr=1e-4)
    model_base = model_base.to(device)

    print("Training steps...")
    losses = []
    for step in range(NUM_STEPS):
        loss = train_step(model_base, batch, optimizer, device)
        losses.append(loss)
        print(f"  Step {step + 1}: loss = {loss:.4f}")

    print(f"Average loss: {sum(losses) / len(losses):.4f}")
    print()

    # ========== Test 2: LoRA (Default config) ==========
    print("=" * 70)
    print("Test 2: LoRA (r=8, c_attn only)")
    print("=" * 70)

    model_lora = AutoModelForCausalLM.from_pretrained(Model_NAME)
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["c_attn"],
    )
    model_lora = get_peft_model(model_lora, lora_config)

    total_params, trainable_params = count_parameters(model_lora)

    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Percentage: {100 * trainable_params / total_params:.2f}%")
    print()

    optimizer = torch.optim.AdamW(model_lora.parameters(), lr=1e-4)
    model_lora = model_lora.to(device)

    print("Training steps...")
    losses = []
    for step in range(NUM_STEPS):
        loss = train_step(model_lora, batch, optimizer, device)
        losses.append(loss)
        print(f"  Step {step + 1}: loss = {loss:.4f}")

    print(f"Average loss: {sum(losses) / len(losses):.4f}")
    print()

    # ========== Test 3: LoRA (More modules) ==========
    print("=" * 70)
    print("Test 3: LoRA (r=16, c_attn + c_proj)")
    print("=" * 70)

    model_lora2 = AutoModelForCausalLM.from_pretrained(Model_NAME)
    lora_config2 = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["c_attn", "c_proj"],
    )
    model_lora2 = get_peft_model(model_lora2, lora_config2)

    total_params, trainable_params = count_parameters(model_lora2)

    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Percentage: {100 * trainable_params / total_params:.2f}%")
    print()

    optimizer = torch.optim.AdamW(model_lora2.parameters(), lr=1e-4)
    model_lora2 = model_lora2.to(device)

    print("Training steps...")
    losses = []
    for step in range(NUM_STEPS):
        loss = train_step(model_lora2, batch, optimizer, device)
        losses.append(loss)
        print(f"  Step {step + 1}: loss = {loss:.4f}")

    print(f"Average loss: {sum(losses) / len(losses):.4f}")
    print()

    # ========== Test 4: Prompt Tuning ==========
    print("=" * 70)
    print("Test 4: Prompt Tuning (20 virtual tokens)")
    print("=" * 70)

    model_prompt = AutoModelForCausalLM.from_pretrained(Model_NAME)
    prompt_config = PromptTuningConfig(
        task_type=TaskType.CAUSAL_LM,
        num_virtual_tokens=20,
        prompt_tuning_init=PromptTuningInit.RANDOM,
        tokenizer_name_or_path=Model_NAME,
    )
    model_prompt = get_peft_model(model_prompt, prompt_config)

    total_params, trainable_params = count_parameters(model_prompt)

    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Percentage: {100 * trainable_params / total_params:.4f}%")
    print()

    optimizer = torch.optim.AdamW(model_prompt.parameters(), lr=1e-3)
    model_prompt = model_prompt.to(device)

    print("Training steps...")
    losses = []
    for step in range(NUM_STEPS):
        loss = train_step(model_prompt, batch, optimizer, device)
        losses.append(loss)
        print(f"  Step {step + 1}: loss = {loss:.4f}")

    print(f"Average loss: {sum(losses) / len(losses):.4f}")
    print()

    # ========== Summary ==========
    print("=" * 70)
    print("Summary")
    print("=" * 70)
    print()
    print("Key Takeaways:")
    print("  1. Base model: All 124M parameters trainable - expensive!")
    print("  2. LoRA (r=8): ~0.1% of parameters trainable - efficient!")
    print("  3. LoRA (r=16, more modules): ~0.2% trainable - more capacity")
    print("  4. Prompt Tuning: ~0.02% trainable - extremely efficient!")
    print()
    print("For production use:")
    print("  • Start with LoRA (r=8) - good balance of performance/cost")
    print("  • Increase rank (r=16-32) for complex tasks")
    print("  • Use prompt tuning for many specialized prompts")
    print()


if __name__ == "__main__":
    main()