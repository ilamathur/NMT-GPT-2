"""Configuration dataclasses for LoRA fine-tuning."""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any


@dataclass
class ModelConfig:
    """Model configuration."""
    model_name_or_path: str = "gpt2"
    trust_remote_code: bool = False
    use_flash_attention: bool = False
    torch_dtype: str = "float16"  # "float32", "float16", "bfloat16"
    device_map: Optional[str] = "auto"  # "auto", "balanced", None


@dataclass
class DataConfig:
    """Data configuration."""
    train_file: str = ""
    validation_file: str = ""
    test_file: str = ""
    dataset_name: Optional[str] = None  # HuggingFace dataset name
    dataset_config: Optional[str] = None  # HuggingFace dataset config
    max_length: int = 512
    text_column: str = "text"
    tokenizer_name_or_path: Optional[str] = None  # defaults to model_name_or_path
    pad_to_max_length: bool = False
    preprocessing_num_workers: int = 4
    load_from_cache_file: bool = True


@dataclass
class LoRAConfig:
    """LoRA configuration."""
    use_lora: bool = True
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: Optional[List[str]] = None  # None for auto-detection
    lora_bias: str = "none"  # "none", "all", "lora_only"
    lora_task_type: str = "CAUSAL_LM"
    load_in_8bit: bool = False
    load_in_4bit: bool = False
    bnb_4bit_compute_dtype: str = "float16"
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = False
    merge_and_save: bool = False  # Merge LoRA adapters into base model on save


@dataclass
class TrainConfig:
    """Training configuration."""
    output_dir: str = "./outputs"
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 1
    learning_rate: float = 5e-4
    weight_decay: float = 0.01
    lr_scheduler_type: str = "cosine"
    warmup_steps: int = 100
    warmup_ratio: Optional[float] = None
    logging_steps: int = 10
    save_steps: int = 500
    eval_steps: int = 500
    save_total_limit: int = 3
    seed: int = 42
    fp16: bool = True
    bf16: bool = False
    max_grad_norm: float = 1.0
    gradient_checkpointing: bool = False
    dataloader_num_workers: int = 4
    report_to: List[str] = field(default_factory=lambda: ["tensorboard"])
    run_name: Optional[str] = None
    local_rank: int = -1
    deepspeed: Optional[str] = None


@dataclass
class EvalConfig:
    """Evaluation configuration."""
    output_dir: str = "./outputs/eval"
    metrics: List[str] = field(default_factory=lambda: ["perplexity"])
    max_length: int = 512
    batch_size: int = 8
    num_samples: Optional[int] = None  # Limit evaluation to N samples


@dataclass
class InferenceConfig:
    """Inference configuration."""
    model_path: str = "./outputs"
    adapter_path: Optional[str] = None
    max_new_tokens: int = 100
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    num_return_sequences: int = 1
    do_sample: bool = True
    repetition_penalty: float = 1.0
    prompt_file: Optional[str] = None
    prompts: List[str] = field(default_factory=list)
    batch_size: int = 4


@dataclass
class Config:
    """Main configuration class."""
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "Config":
        """Load configuration from YAML file."""
        import yaml
        from omegaconf import OmegaConf

        omega_conf = OmegaConf.load(yaml_path)
        return cls(**OmegaConf.to_container(omega_conf))

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "Config":
        """Create Config from dictionary."""
        return cls(**config_dict)

    def merge_with_dict(self, config_dict: Dict[str, Any]) -> None:
        """Update configuration with dictionary values."""
        from dataclasses import fields

        for section, values in config_dict.items():
            if hasattr(self, section):
                section_obj = getattr(self, section)
                for key, value in values.items():
                    if hasattr(section_obj, key):
                        setattr(section_obj, key, value)

    def __str__(self) -> str:
        """String representation of configuration."""
        lines = ["Configuration:"]
        for section in ["model", "data", "lora", "train", "eval", "inference"]:
            section_obj = getattr(self, section)
            lines.append(f"\n  [{section}]")
            for field_name, field_value in section_obj.__dict__.items():
                lines.append(f"    {field_name}: {field_value}")
        return "\n".join(lines)