"""LoRA model setup and utilities using PEFT."""

import os
from typing import Optional, Union
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    PeftModel,
)
from peft.utils import TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING

from nmt_gpt2.config import Config


def get_auto_target_modules(model_name_or_path: str) -> list:
    """
    Automatically detect LoRA target modules based on model architecture.

    Args:
        model_name_or_path: Model name or path

    Returns:
        List of target module names
    """
    # Try to get model type from config
    try:
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(model_name_or_path)
        model_type = getattr(config, "model_type", None)

        if model_type and model_type in TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING:
            return TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING[model_type]
    except Exception:
        pass

    # Fallback to common patterns for GPT-2 and GPT-NeoX
    if "gpt2" in model_name_or_path.lower():
        return ["c_attn", "c_proj", "c_fc"]
    elif "gpt-neox" in model_name_or_path.lower():
        return ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"]
    elif "llama" in model_name_or_path.lower():
        return ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    else:
        # Default to common attention projection layers
        return ["q_proj", "v_proj", "k_proj", "o_proj", "c_attn", "c_proj"]


def get_lora_model(
    model_name_or_path: str,
    config: Config,
    tokenizer: Optional[Any] = None,
) -> PreTrainedModel:
    """
    Load a model with LoRA adapters applied.

    Args:
        model_name_or_path: Base model name or path
        config: Configuration object
        tokenizer: Optional tokenizer (needed for special tokens)

    Returns:
        Model with LoRA adapters
    """
    lora_config = config.lora

    # Prepare quantization config if needed
    quantization_config = None
    if lora_config.load_in_8bit:
        quantization_config = BitsAndBytesConfig(load_in_8bit=True)
    elif lora_config.load_in_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=getattr(torch, lora_config.bnb_4bit_compute_dtype),
            bnb_4bit_quant_type=lora_config.bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=lora_config.bnb_4bit_use_double_quant,
        )

    # Load torch_dtype
    torch_dtype = getattr(torch, config.model.torch_dtype, None)

    # Load base model
    model_kwargs = {
        "trust_remote_code": config.model.trust_remote_code,
    }
    if quantization_config is not None:
        model_kwargs["quantization_config"] = quantization_config
        model_kwargs["device_map"] = config.model.device_map or "auto"
    else:
        model_kwargs["torch_dtype"] = torch_dtype
        model_kwargs["device_map"] = config.model.device_map

    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **model_kwargs)

    # Resize embeddings if needed
    if tokenizer is not None and model.config.vocab_size != len(tokenizer):
        model.resize_token_embeddings(len(tokenizer))

    # Prepare for k-bit training if quantized
    if lora_config.load_in_8bit or lora_config.load_in_4bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=config.train.gradient_checkpointing,
        )

    # Apply gradient checkpointing
    if config.train.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    # Create LoRA config
    lora_target_modules = lora_config.lora_target_modules
    if lora_target_modules is None:
        lora_target_modules = get_auto_target_modules(model_name_or_path)

    lora_config_obj = LoraConfig(
        r=lora_config.lora_r,
        lora_alpha=lora_config.lora_alpha,
        lora_dropout=lora_config.lora_dropout,
        bias=lora_config.lora_bias,
        task_type=lora_config.lora_task_type,
        target_modules=lora_target_modules,
    )

    # Apply LoRA
    model = get_peft_model(model, lora_config_obj)

    # Print trainable parameters
    model.print_trainable_parameters()

    return model


def save_lora_adapter(
    model: Union[PreTrainedModel, PeftModel],
    output_dir: str,
    tokenizer: Any,
    merge_and_save: bool = False,
) -> None:
    """
    Save LoRA adapter (and optionally merged model).

    Args:
        model: Model to save
        output_dir: Output directory
        tokenizer: Tokenizer to save
        merge_and_save: Whether to merge adapters into base model
    """
    os.makedirs(output_dir, exist_ok=True)

    if isinstance(model, PeftModel):
        if merge_and_save:
            # Merge adapter into base model
            merged_model = model.merge_and_unload()
            merged_model.save_pretrained(output_dir)
            print(f"✓ Merged model saved to {output_dir}")
        else:
            # Save only adapters
            model.save_pretrained(output_dir)
            print(f"✓ LoRA adapters saved to {output_dir}")
    else:
        # No LoRA, save full model
        model.save_pretrained(output_dir)
        print(f"✓ Full model saved to {output_dir}")

    # Save tokenizer
    if tokenizer is not None:
        tokenizer.save_pretrained(output_dir)
        print(f"✓ Tokenizer saved to {output_dir}")


def load_lora_adapter(
    model_name_or_path: str,
    adapter_path: str,
    config: Config,
) -> PeftModel:
    """
    Load base model and add LoRA adapters.

    Args:
        model_name_or_path: Base model name or path
        adapter_path: Path to LoRA adapter
        config: Configuration object

    Returns:
        Model with loaded LoRA adapters
    """
    torch_dtype = getattr(torch, config.model.torch_dtype, None)

    # Load base model
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=torch_dtype,
        device_map=config.model.device_map or "auto",
        trust_remote_code=config.model.trust_remote_code,
    )

    # Load and apply LoRA adapters
    model = PeftModel.from_pretrained(base_model, adapter_path)

    print(f"✓ Loaded LoRA adapters from {adapter_path}")

    return model


def load_merged_model(
    model_path: str,
    config: Config,
) -> PreTrainedModel:
    """
    Load a merged model (base + LoRA).

    Args:
        model_path: Path to merged model
        config: Configuration object

    Returns:
        Loaded model
    """
    torch_dtype = getattr(torch, config.model.torch_dtype, None)

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        device_map=config.model.device_map or "auto",
        trust_remote_code=config.model.trust_remote_code,
    )

    print(f"✓ Loaded merged model from {model_path}")

    return model