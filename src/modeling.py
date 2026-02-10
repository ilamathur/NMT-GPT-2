"""
Model loading and LoRA configuration utilities.
"""

import logging
from typing import Dict, List, Optional, Any

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
)
from peft import (
    LoraConfig,
inda,
    get_peft_model,
    PeftModel,
    TaskType,
    prepare_model_for_kbit_training,
)

logger = logging.getLogger(__name__)


def load_tokenizer(
    model_name_or_path: str,
    use_fast: bool = True,
    trust_remote_code: bool = False,
) -> AutoTokenizer:
    """
    Load tokenizer for the base model.
    
    Args:
        model_name_or_path: Path or name of the model
        use_fast: Whether to use fast tokenizer
        trust_remote_code: Whether to trust remote code
    
    Returns:
        Loaded tokenizer
    """
    logger.info(f"Loading tokenizer from {model_name_or_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        use_fast=use_fast,
        trust_remote_code=trust_remote_code,
    )
    
    # GPT-2 doesn't have a pad token by default
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        logger.info("Set pad_token to eos_token")
    
    return tokenizer


def load_base_model(
    model_name_or_path: str,
    trust_remote_code: bool = False,
    gradient_checkpointing: bool = False,
    torch_dtype: Optional[torch.dtype] = None,
) -> AutoModelForCausalLM:
    """
    Load base causal language model.
    
    Args:
        model_name_or_path: Path or name of the model
        trust_remote_code: Whether to trust remote code
        gradient_checkpointing: Whether to enable gradient checkpointing
        torch_dtype: Data type for model weights
    
    Returns:
        Loaded model
    """
    logger.info(f"Loading base model from {model_name_or_path}")
    
    model_kwargs = {"trust_remote_code": trust_remote_code}
    if torch_dtype is not None:
        model_kwargs["torch_dtype"] = torch_dtype
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        **model_kwargs,
    )
    
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
        logger.info("Enabled gradient checkpointing")
    
    return model


def create_lora_config(
    r: int = 4,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    bias: str = "none",
    task_type: TaskType = TaskType.CAUSAL_LM,
    target_modules: Optional[List[str]] = None,
    inference_mode: bool = False,
    modules_to_save: Optional[List[str]] = None,
) -> LoraConfig:
    """
    Create LoRA configuration.
    
    Args:
        r: LoRA rank (Spreading Factor)
        lora_alpha: LoRA alpha parameter
        lora_dropout: Dropout probability for LoRA layers
        bias: Bias training strategy
        task_type: Task type (CAUSAL_LM for generation)
        target_modules: List of module names to apply LoRA to
        inference_mode: Whether in inference mode
        modules_to_save: List of modules to train fully (without LoRA)
    
    Returns:
        LoRA configuration
    """
    logger.info(f"Creating LoRA config with rank (spreading factor)={r}, alpha={lora_alpha}")
    
    config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias=bias,
        task_type=task_type,
        target_modules=target_modules,
        inference_mode=inference_mode,
        modules_to_save=modules_to_save or [],
    )
    
    return config


def setup_lora_model(
    base_model: AutoModelForCausalLM,
    lora_config: LoraConfig,
    prepare_for_training: bool = True,
) -> PeftModel:
    """
    Apply LoRA to the base model.
    
    Args:
        base_model: The base model to wrap
        lora_config: LoRA configuration
        prepare_for_training: Whether to prepare model for efficient training
    
    Returns:
        LoRA-wrapped model
    """
    logger.info("Applying LoRA to model...")
    
    if prepare_for_training:
        # Prepare model for training (if using quantization, this handles it properly)
        # For full fine-tuning, we mainly want to enable efficient training
        model = get_peft_model(base_model, lora_config)
    else:
        model = get_peft_model(base_model, lora_config)
    
    # Print trainable parameters
    model.print_trainable_parameters()
    
    return model


def load_model_with_lora(
    base_model_name_or_path: str,
    lora_adapter_path: str,
    trust_remote_code: bool = False,
    torch_dtype: Optional[torch.dtype] = None,
) -> PeftModel:
    """
    Load base model and attach LoRA adapter for inference.
    
    Args:
        base_model_name_or_path: Path or name of the base model
        lora_adapter_path: Path to the saved LoRA adapter
        trust_remote_code: Whether to trust remote code
        torch_dtype: Data type for model weights
    
    Returns:
        Model with loaded LoRA adapter
    """
    logger.info(f"Loading base model from {base_model_name_or_path}")
    logger.info(f"Loading LoRA adapter from {lora_adapter_path}")
    
    model_kwargs = {"trust_remote_code": trust_remote_code}
    if torch_dtype is not None:
        model_kwargs["torch_dtype"] = torch_dtype
    
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name_or_path,
        **model_kwargs,
    )
    
    model = PeftModel.from_pretrained(base_model, lora_adapter_path)
    
    return model


def get_target_modules_for_architecture(model_name: str) -> List[str]:
    """
    Get recommended target modules for LoRA based on model architecture.
    
    Args:
        model_name: Name or path of the model
    
    Returns:
        List of target module names
    """
    model_name_lower = model_name.lower()
    
    # GPT-2 and GPT-Neo
    if "gpt2" in model_name_lower or "gpt-neo" in model_name_lower:
        return ["c_attn", "c_proj"]
    
    # GPT-NeoX, LLaMA, Mistral
    elif any(x in model_name_lower for x in ["neox", "llama", "mistral", "zephyr", "pygmalion"]):
        return ["q_proj", "k_proj", "v_proj", "o_proj"]
    
    # BLOOM
    elif "bloom" in model_name_lower:
        return ["query_key_value", "dense"]
    
    # OPT
    elif "opt" in model_name_lower:
        return ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]
    
    # T5
    elif "t5" in model_name_lower:
        return ["q", "k", "v", "o", "wi", "wo"]
    
    # Default fallback (works for many models)
    else:
        logger.warning(f"Unknown architecture {model_name}, using default target modules")
        return ["q_proj", "v_proj", "k_proj", "o_proj"]


def count_parameters(model: torch.nn.Module, only_trainable: bool = False) -> Dict[str, int]:
    """
    Count model parameters.
    
    Args:
        model: PyTorch model
        only_trainable: Whether to count only trainable parameters
    
    Returns:
        Dictionary with parameter counts
    """
    if only_trainable:
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
    else:
        params = sum(p.numel() for p in model.parameters())
        total_params = params
    
    return {
        "trainable_params" if only_trainable else "total_params": params,
        "total_params": total_params,
    }