#!/usr/bin/env python3
"""
Quick test script to verify LoRA implementation.

This script creates a small model with LoRA and verifies:
1. LoRA layers are properly initialized
2. Only LoRA parameters are trainable
3. Forward and backward passes work correctly
"""

import sys
from pathlib import Path
import torch

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.models.gpt2_lora import GPT2LoRAForTranslation, GPT2LoRAConfig, count_lora_parameters


def test_lora_implementation():
    """Test basic LoRA functionality."""
    print("=" * 60)
    print("Testing LoRA Implementation")
    print("=" * 60)

    # Create LoRA config
    lora_config = GPT2LoRAConfig(
        r=4,  # Small rank for testing
        lora_alpha=8,
        lora_dropout=0.1,
        target_modules=["c_attn", "c_proj", "c_fc"],
    )

    print("\n1. Initializing GPT-2 with LoRA...")
    model = GPT2LoRAForTranslation(
        model_name_or_path="gpt2",
        lora_config=lora_config,
    )
    print("✓ Model initialized successfully")

    # Check parameter counts
    print("\n2. Checking parameter counts...")
    stats = count_lora_parameters(model.model)
    print(f"   Total parameters: {stats['total_params']:,}")
    print(f"   Trainable parameters: {stats['trainable_params']:,}")
    print(f"   LoRA parameters: {stats['lora_params']:,}")
    print(f"   Trainable percentage: {stats['trainable_percentage']:.4f}%")

    # Verify only LoRA parameters are trainable
    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable_count == stats['trainable_params'], "Mismatch in trainable parameters!"
    print("✓ Only LoRA parameters are trainable")

    # Test forward pass
    print("\n3. Testing forward pass...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.model.to(device)

    # Create dummy input
    batch_size = 2
    seq_length = 10
    input_ids = torch.randint(0, 50257, (batch_size, seq_length), device=device)
    attention_mask = torch.ones_like(input_ids)
    labels = input_ids.clone()

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
    )

    assert outputs.loss is not None, "Loss should not be None"
    print(f"   Loss: {outputs.loss.item():.4f}")
    print("✓ Forward pass successful")

    # Test backward pass
    print("\n4. Testing backward pass...")
    outputs.loss.backward()

    # Check that only LoRA parameters have gradients
    lora_params_with_grad = 0
    non_lora_params_with_grad = 0

    for name, param in model.named_parameters():
        if param.grad is not None:
            if 'lora_' in name:
                lora_params_with_grad += 1
            else:
                non_lora_params_with_grad += 1

    print(f"   LoRA parameters with gradients: {lora_params_with_grad}")
    print(f"   Non-LoRA parameters with gradients: {non_lora_params_with_grad}")

    assert non_lora_params_with_grad == 0, "Non-LoRA parameters should not have gradients!"
    assert lora_params_with_grad > 0, "LoRA parameters should have gradients!"
    print("✓ Backward pass successful")

    # Test saving and loading
    print("\n5. Testing save and load...")
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = Path(tmpdir) / "test_lora.pt"
        model.save_lora_weights(str(save_path))
        print(f"   Saved LoRA weights to {save_path}")

        # Create new model and load weights
        model2 = GPT2LoRAForTranslation(
            model_name_or_path="gpt2",
            lora_config=lora_config,
        )
        model2.model.to(device)
        model2.load_lora_weights(str(save_path))
        print("   Loaded LoRA weights into new model")

        # Verify weights match
        for (n1, p1), (n2, p2) in zip(
            model.named_parameters(),
            model2.named_parameters()
        ):
            if 'lora_' in n1:
                assert torch.allclose(p1, p2), f"Mismatch in {n1}"

        print("✓ Save and load successful")

    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)
    print(f"\nSummary:")
    print(f"- Model has {stats['total_params']:,} total parameters")
    print(f"- Only {stats['trainable_params']:,} ({stats['trainable_percentage']:.4f}%) are trainable")
    print(f"- LoRA reduces trainable parameters by {100 - stats['trainable_percentage']:.2f}%")
    print(f"- Device: {device}")


if __name__ == '__main__':
    try:
        test_lora_implementation()
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
