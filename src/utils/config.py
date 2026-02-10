"""Configuration utilities for GPT-2 fine-tuning experiments.

Provides centralized argument parsing and configuration management.
"""

import argparse
import os
import yaml
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelConfig:
    """Model configuration.

    Args:
        model_name_or_path: Hugging Face model name or local path (e.g., "gpt2", "gpt2-medium")
        use_fast_tokenizer: Use fast tokenizer implementation
    """

    model_name_or_path: str = "gpt2"
    use_fast_tokenizer: bool = True


@dataclass
class DataConfig:
    """Data configuration.

    Args:
        dataset_name: Dataset name or path
        dataset_format: 'hf', 'json', 'jsonl', or 'csv'
        mode: 'causal_lm' or 'instruction'
        text_field: Field name for causal LM text
        prompt_field: Field name for instruction prompts
        response_field: Field name for instruction responses
        max_length: Maximum sequence length
        max_samples: Optional limit on dataset size
        use_synthetic: Use synthetic dataset for testing
        synthetic_mode: 'causal_lm' or 'instruction' for synthetic data
    """

    dataset_name: str = "wikitext"
    dataset_format: str = "hf"
    mode: str = "causal_lm"  # 'causal_lm' or 'instruction'
    text_field: str = "text"
    prompt_field: str = "prompt"
    response_field: str = "response"
    max_length: int = 512
    max_samples: Optional[int] = None
    use_synthetic: bool = False
    synthetic_mode: str = "instruction"


@dataclass
class TrainingConfig:
    """Training configuration.

    Args:
        output_dir: Directory to save checkpoints and logs
        num_train_epochs: Number of training epochs
        per_device_train_batch_size: Batch size per device
        gradient_accumulation_steps: Gradient accumulation steps
        learning_rate: Learning rate
        weight_decay: Weight decay
        warmup_ratio: Warmup ratio
        max_grad_norm: Maximum gradient norm for clipping
        lr_scheduler_type: Learning rate scheduler
        fp16: Use FP16 mixed precision
        bf16: Use BF16 mixed precision
        logging_steps: Logging frequency
        save_steps: Checkpoint saving frequency
        eval_steps: Evaluation frequency
        seed: Random seed
    """

    output_dir: str = "./output"
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 1
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    max_grad_norm: float = 1.0
    lr_scheduler_type: str = "cosine"
    fp16: bool = False
    bf16: bool = True
    logging_steps: int = 10
    save_steps: int = 500
    eval_steps: int = 500
    seed: int = 42


@dataclass
class LoRAConfig:
    """LoRA (Low-Rank Adaptation) configuration.

    Args:
        use_lora: Enable LoRA
        r: LoRA rank
        lora_alpha: LoRA alpha parameter
        lora_dropout: LoRA dropout
        target_modules: Target modules for LoRA adapters
        lora_bias: LoRA bias configuration
        merge_weights: Whether to merge LoRA weights into base model
    """

    use_lora: bool = True
    r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: tuple = field(default_factory=lambda: ("c_attn", "c_proj"))
    lora_bias: str = "none"
    merge_weights: bool = False


@dataclass
class PromptTuningConfig:
    """Prompt tuning configuration.

    Args:
        use_prompt_tuning: Enable prompt tuning
        num_virtual_tokens: Number of virtual tokens to learn
        prompt_tuning_init: Initialization method ('text' or 'random')
        prompt_tuning_init_text: Text for initialization
    """

    use_prompt_tuning: bool = False
    num_virtual_tokens: int = 20
    prompt_tuning_init: str = "text"
    prompt_tuning_init_text: str = "Classify if the sentiment is positive or negative."


@dataclass
class ExperimentConfig:
    """Complete experiment configuration.

    Args:
        model: ModelConfig
        data: DataConfig
        training: TrainingConfig
        lora: LoRAConfig
        prompt_tuning: PromptTuningConfig
    """

    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    prompt_tuning: PromptTuningConfig = field(default_factory=PromptTuningConfig)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed arguments
    """
    parser = argparse.ArgumentParser(description="Fine-tune GPT-2 with PEFT methods")

    # Model args
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default="gpt2",
        help="Hugging Face model name or local path",
    )

    # Data args
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="wikitext",
        help="Dataset name or path",
    )
    parser.add_argument(
        "--dataset_format",
        type=str,
        default="hf",
        choices=["hf", "json", "jsonl", "csv"],
        help="Dataset format",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="causal_lm",
        choices=["causal_lm", "instruction"],
        help="Training mode",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=512,
        help="Maximum sequence length",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Limit dataset size (for testing)",
    )
    parser.add_argument(
        "--use_synthetic",
        action="store_true",
        help="Use synthetic dataset",
    )

    # Training args
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./output",
        help="Output directory",
    )
    parser.add_argument(
        "--num_train_epochs",
        type=int,
        default=3,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--per_device_train_batch_size",
        type=int,
        default=4,
        help="Batch size per device",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=5e-4,
        help="Learning rate",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Use FP16 mixed precision",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )

    # LoRA args
    parser.add_argument(
        "--lora_r",
        type=int,
        default=8,
        help="LoRA rank",
    )
    parser.add_argument(
        "--lora_alpha",
        type=int,
        default=16,
        help="LoRA alpha",
    )
    parser.add_argument(
        "--lora_dropout",
        type=float,
        default=0.05,
        help="LoRA dropout",
    )

    # Prompt tuning args
    parser.add_argument(
        "--num_virtual_tokens",
        type=int,
        default=20,
        help="Number of virtual tokens for prompt tuning",
    )

    # Config file
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file (overrides other args)",
    )

    return parser.parse_args()


def load_config_from_yaml(config_path: str) -> ExperimentConfig:
    """Load configuration from YAML file.

    Args:
        config_path: Path to YAML config file

    Returns:
        ExperimentConfig
    """
    with open(config_path, "r") as f:
        config_dict = yaml.safe_load(f)

    return ExperimentConfig(**config_dict)


def get_config() -> ExperimentConfig:
    """Get configuration from command-line args or YAML file.

    Returns:
        ExperimentConfig
    """
    args = parse_args()

    if args.config:
        config = load_config_from_yaml(args.config)
    else:
        config = ExperimentConfig()

    # Override with command-line arguments (taking precedence)
    if args.model_name_or_path:
        config.model.model_name_or_path = args.model_name_or_path
    if args.dataset_name:
        config.data.dataset_name = args.dataset_name
    if args.dataset_format:
        config.data.dataset_format = args.dataset_format
    if args.mode:
        config.data.mode = args.mode
    if args.max_length:
        config.data.max_length = args.max_length
    if args.max_samples:
        config.data.max_samples = args.max_samples
    if args.use_synthetic:
        config.data.use_synthetic = True

    if args.output_dir:
        config.training.output_dir = args.output_dir
    if args.num_train_epochs:
        config.training.num_train_epochs = args.num_train_epochs
    if args.per_device_train_batch_size:
        config.training.per_device_train_batch_size = args.per_device_train_batch_size
    if args.learning_rate:
        config.training.learning_rate = args.learning_rate
    if args.fp16:
        config.training.fp16 = True
        config.training.bf16 = False
    if args.seed:
        config.training.seed = args.seed

    if args.lora_r:
        config.lora.r = args.lora_r
    if args.lora_alpha:
        config.lora.lora_alpha = args.lora_alpha
    if args.lora_dropout:
        config.lora.lora_dropout = args.lora_dropout

    if args.num_virtual_tokens:
        config.prompt_tuning.num_virtual_tokens = args.num_virtual_tokens

    # Create output directory
    os.makedirs(config.training.output_dir, exist_ok=True)

    return config