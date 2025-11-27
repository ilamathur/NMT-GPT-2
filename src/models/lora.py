"""
LoRA (Low-Rank Adaptation) implementation for fine-tuning large language models.

Paper: LoRA: Low-Rank Adaptation of Large Language Models
https://arxiv.org/abs/2106.09685
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, List


class LoRALayer(nn.Module):
    """
    Base LoRA layer that can be applied to any linear layer.

    LoRA adds trainable low-rank matrices A and B to a frozen pre-trained weight matrix W.
    The forward pass computes: h = Wx + (alpha/r) * BAx

    Args:
        r: Rank of the low-rank matrices (smaller = fewer parameters)
        lora_alpha: Scaling factor for LoRA weights
        lora_dropout: Dropout probability for LoRA layers
    """
    def __init__(
        self,
        r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.0,
    ):
        super().__init__()
        self.r = r
        self.lora_alpha = lora_alpha
        # Scale factor: alpha/r
        self.scaling = lora_alpha / r if r > 0 else 1.0

        if lora_dropout > 0.0:
            self.lora_dropout = nn.Dropout(p=lora_dropout)
        else:
            self.lora_dropout = nn.Identity()


class LoRALinear(nn.Module):
    """
    Linear layer with LoRA adaptation.

    This wraps a standard linear layer and adds low-rank adaptation matrices.
    The original weights are frozen, and only the LoRA parameters are trained.

    Args:
        in_features: Size of input features
        out_features: Size of output features
        r: LoRA rank
        lora_alpha: LoRA scaling factor
        lora_dropout: Dropout probability
        merge_weights: Whether to merge LoRA weights into the base weights
        bias: Whether to include bias term
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        merge_weights: bool = False,
        bias: bool = True,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.r = r
        self.lora_alpha = lora_alpha
        self.merge_weights = merge_weights

        # Create the base linear layer (will be frozen)
        self.linear = nn.Linear(in_features, out_features, bias=bias)

        # LoRA parameters
        if r > 0:
            self.lora_A = nn.Parameter(torch.zeros(r, in_features))
            self.lora_B = nn.Parameter(torch.zeros(out_features, r))
            self.scaling = lora_alpha / r

            if lora_dropout > 0.0:
                self.lora_dropout = nn.Dropout(p=lora_dropout)
            else:
                self.lora_dropout = nn.Identity()

            # Initialize LoRA weights
            self.reset_lora_parameters()

        # Flag to track if weights are merged
        self.merged = False

    def reset_lora_parameters(self):
        """Initialize LoRA parameters using Kaiming uniform for A and zeros for B."""
        if hasattr(self, 'lora_A'):
            # Initialize A with Kaiming uniform (same as nn.Linear)
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            # Initialize B to zero so that initially LoRA has no effect
            nn.init.zeros_(self.lora_B)

    def merge_lora_weights(self):
        """Merge LoRA weights into the base weights for inference efficiency."""
        if self.r > 0 and not self.merged:
            # W_new = W + scaling * B @ A
            self.linear.weight.data += (self.lora_B @ self.lora_A) * self.scaling
            self.merged = True

    def unmerge_lora_weights(self):
        """Unmerge LoRA weights from the base weights."""
        if self.r > 0 and self.merged:
            # W_new = W - scaling * B @ A
            self.linear.weight.data -= (self.lora_B @ self.lora_A) * self.scaling
            self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with LoRA adaptation.

        Args:
            x: Input tensor of shape (batch_size, seq_len, in_features)

        Returns:
            Output tensor of shape (batch_size, seq_len, out_features)
        """
        if self.r > 0 and not self.merged:
            # Standard forward: Wx
            result = self.linear(x)
            # Add LoRA adaptation: (alpha/r) * BAx
            # x @ A^T @ B^T = x @ (BA)^T
            lora_out = self.lora_dropout(x) @ self.lora_A.T @ self.lora_B.T
            result += lora_out * self.scaling
            return result
        else:
            # If merged or r=0, just use the standard linear layer
            return self.linear(x)

    def extra_repr(self) -> str:
        """String representation for debugging."""
        return f'in_features={self.in_features}, out_features={self.out_features}, ' \
               f'r={self.r}, lora_alpha={self.lora_alpha}, merged={self.merged}'


def mark_only_lora_as_trainable(model: nn.Module, bias: str = 'none') -> None:
    """
    Freeze all parameters except LoRA parameters.

    Args:
        model: The model to modify
        bias: Which bias parameters to train ('none', 'all', or 'lora_only')
    """
    for name, param in model.named_parameters():
        if 'lora_' not in name:
            param.requires_grad = False

    if bias == 'none':
        return
    elif bias == 'all':
        for name, param in model.named_parameters():
            if 'bias' in name:
                param.requires_grad = True
    elif bias == 'lora_only':
        for name, param in model.named_parameters():
            if 'lora_' in name and 'bias' in name:
                param.requires_grad = True


def get_lora_parameters(model: nn.Module) -> List[nn.Parameter]:
    """
    Get all LoRA parameters from a model.

    Args:
        model: The model to extract parameters from

    Returns:
        List of LoRA parameters
    """
    lora_params = []
    for name, param in model.named_parameters():
        if 'lora_' in name and param.requires_grad:
            lora_params.append(param)
    return lora_params


def count_lora_parameters(model: nn.Module) -> dict:
    """
    Count trainable and total parameters in the model.

    Args:
        model: The model to count parameters for

    Returns:
        Dictionary with parameter counts
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    lora_params = sum(p.numel() for n, p in model.named_parameters() if 'lora_' in n)

    return {
        'total_params': total_params,
        'trainable_params': trainable_params,
        'lora_params': lora_params,
        'trainable_percentage': 100 * trainable_params / total_params if total_params > 0 else 0
    }
