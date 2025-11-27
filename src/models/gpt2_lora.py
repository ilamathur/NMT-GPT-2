"""
GPT-2 model with LoRA (Low-Rank Adaptation) for efficient fine-tuning.

This module provides utilities to convert a pre-trained GPT-2 model to use LoRA layers.
"""

import torch
import torch.nn as nn
from transformers import GPT2LMHeadModel, GPT2Config, GPT2Tokenizer
from typing import Optional, List, Union, Dict, Any
import re

from .lora import LoRALinear, mark_only_lora_as_trainable, count_lora_parameters


class GPT2LoRAConfig:
    """Configuration for LoRA adaptation of GPT-2."""
    def __init__(
        self,
        r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        target_modules: Optional[List[str]] = None,
        bias: str = "none",
        merge_weights: bool = False,
    ):
        """
        Args:
            r: Rank of LoRA matrices
            lora_alpha: Scaling factor for LoRA
            lora_dropout: Dropout probability for LoRA layers
            target_modules: List of module names to apply LoRA to
                           Default targets attention and MLP layers
            bias: Bias training strategy ('none', 'all', 'lora_only')
            merge_weights: Whether to merge LoRA weights into base weights
        """
        self.r = r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.target_modules = target_modules or ["c_attn", "c_proj", "c_fc"]
        self.bias = bias
        self.merge_weights = merge_weights

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            'r': self.r,
            'lora_alpha': self.lora_alpha,
            'lora_dropout': self.lora_dropout,
            'target_modules': self.target_modules,
            'bias': self.bias,
            'merge_weights': self.merge_weights,
        }


def convert_linear_to_lora(
    module: nn.Module,
    lora_config: GPT2LoRAConfig,
    target_modules: List[str],
) -> nn.Module:
    """
    Recursively convert Linear layers to LoRA layers in a module.

    Args:
        module: The module to convert
        lora_config: LoRA configuration
        target_modules: List of module names to target

    Returns:
        Modified module with LoRA layers
    """
    for name, child in module.named_children():
        # Check if this module should be converted
        should_convert = any(target in name for target in target_modules)

        if isinstance(child, nn.Linear) and should_convert:
            # Replace the linear layer with LoRA linear layer
            lora_layer = LoRALinear(
                in_features=child.in_features,
                out_features=child.out_features,
                r=lora_config.r,
                lora_alpha=lora_config.lora_alpha,
                lora_dropout=lora_config.lora_dropout,
                merge_weights=lora_config.merge_weights,
                bias=child.bias is not None,
            )

            # Copy the original weights and bias
            lora_layer.linear.weight.data = child.weight.data.clone()
            if child.bias is not None:
                lora_layer.linear.bias.data = child.bias.data.clone()

            # Freeze the original weights
            lora_layer.linear.weight.requires_grad = False
            if lora_layer.linear.bias is not None:
                lora_layer.linear.bias.requires_grad = False

            # Replace the module
            setattr(module, name, lora_layer)
        else:
            # Recursively convert child modules
            convert_linear_to_lora(child, lora_config, target_modules)

    return module


def get_lora_model(
    model_name_or_path: str = "gpt2",
    lora_config: Optional[GPT2LoRAConfig] = None,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> GPT2LMHeadModel:
    """
    Load a pre-trained GPT-2 model and convert it to use LoRA.

    Args:
        model_name_or_path: Name or path of the pre-trained model
        lora_config: LoRA configuration (uses defaults if None)
        device: Device to load the model on

    Returns:
        GPT-2 model with LoRA adaptation
    """
    # Load pre-trained model
    model = GPT2LMHeadModel.from_pretrained(model_name_or_path)

    # Use default config if none provided
    if lora_config is None:
        lora_config = GPT2LoRAConfig()

    # Convert linear layers to LoRA layers
    model = convert_linear_to_lora(model, lora_config, lora_config.target_modules)

    # Freeze all non-LoRA parameters
    mark_only_lora_as_trainable(model, bias=lora_config.bias)

    # Move to device
    model = model.to(device)

    return model


def print_trainable_parameters(model: nn.Module):
    """
    Print statistics about trainable parameters.

    Args:
        model: The model to analyze
    """
    stats = count_lora_parameters(model)

    print(f"=" * 60)
    print(f"Model Parameter Statistics:")
    print(f"=" * 60)
    print(f"Total parameters:      {stats['total_params']:,}")
    print(f"Trainable parameters:  {stats['trainable_params']:,}")
    print(f"LoRA parameters:       {stats['lora_params']:,}")
    print(f"Trainable percentage:  {stats['trainable_percentage']:.4f}%")
    print(f"=" * 60)


def merge_lora_weights(model: nn.Module):
    """
    Merge all LoRA weights into the base model weights.

    This is useful for inference to avoid the overhead of LoRA computation.

    Args:
        model: Model with LoRA layers
    """
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.merge_lora_weights()


def unmerge_lora_weights(model: nn.Module):
    """
    Unmerge LoRA weights from the base model weights.

    Args:
        model: Model with LoRA layers
    """
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.unmerge_lora_weights()


def save_lora_weights(model: nn.Module, save_path: str):
    """
    Save only the LoRA parameters (not the full model).

    This creates a much smaller checkpoint file.

    Args:
        model: Model with LoRA layers
        save_path: Path to save the LoRA weights
    """
    lora_state_dict = {}
    for name, param in model.named_parameters():
        if 'lora_' in name and param.requires_grad:
            lora_state_dict[name] = param.data.cpu()

    torch.save(lora_state_dict, save_path)
    print(f"LoRA weights saved to {save_path}")
    print(f"Number of LoRA parameters: {sum(p.numel() for p in lora_state_dict.values()):,}")


def load_lora_weights(model: nn.Module, load_path: str, device: str = "cuda"):
    """
    Load LoRA parameters into a model.

    Args:
        model: Model with LoRA layers
        load_path: Path to load the LoRA weights from
        device: Device to load the weights on
    """
    lora_state_dict = torch.load(load_path, map_location=device)

    # Load only LoRA parameters
    model_dict = model.state_dict()
    for name, param in lora_state_dict.items():
        if name in model_dict:
            model_dict[name] = param

    model.load_state_dict(model_dict, strict=False)
    print(f"LoRA weights loaded from {load_path}")


class GPT2LoRAForTranslation(nn.Module):
    """
    GPT-2 model with LoRA for sequence-to-sequence translation tasks.

    This wraps GPT2LMHeadModel and provides utilities for translation.
    """
    def __init__(
        self,
        model_name_or_path: str = "gpt2",
        lora_config: Optional[GPT2LoRAConfig] = None,
    ):
        super().__init__()
        self.model = get_lora_model(model_name_or_path, lora_config)
        self.lora_config = lora_config or GPT2LoRAConfig()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        **kwargs
    ):
        """
        Forward pass through the model.

        Args:
            input_ids: Input token IDs
            attention_mask: Attention mask
            labels: Target token IDs for computing loss
            **kwargs: Additional arguments passed to GPT-2

        Returns:
            Model outputs including loss (if labels provided)
        """
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            **kwargs
        )

    def generate(self, *args, **kwargs):
        """Generate text using the model."""
        return self.model.generate(*args, **kwargs)

    def save_lora_weights(self, save_path: str):
        """Save LoRA weights."""
        save_lora_weights(self.model, save_path)

    def load_lora_weights(self, load_path: str):
        """Load LoRA weights."""
        load_lora_weights(self.model, load_path)

    def merge_lora_weights(self):
        """Merge LoRA weights into base model."""
        merge_lora_weights(self.model)

    def unmerge_lora_weights(self):
        """Unmerge LoRA weights from base model."""
        unmerge_lora_weights(self.model)

    def print_trainable_parameters(self):
        """Print trainable parameter statistics."""
        print_trainable_parameters(self.model)
