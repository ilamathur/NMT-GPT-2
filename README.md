# NMT-GPT-2

Production-ready LoRA fine-tuning for language models using HuggingFace Transformers and PEFT.

## Features

- **LoRA Fine-tuning**: Efficient parameter-efficient fine-tuning with PEFT
- **QLoRA Support**: Optional 4-bit and 8-bit quantization for memory efficiency
- **Flexible Data Loading**: Support for HuggingFace datasets and local JSONL files
- **Training & Evaluation**: Built-in perplexity evaluation and metrics
- **Inference**: Ready-to-use inference script with configurable generation
- **Production Ready**: CI/CD, logging (TensorBoard/W&B), and distributed training support

## Installation

```bash
# Clone the repository
git clone <repo-url>
cd NMT-GPT-2

# Install with all dependencies
pip install -e ".[all]"

# Or install minimal dependencies
pip install -e .
```

## Quick Start

### 1. Prepare Your Data

Create a JSONL file with your training data:

```jsonl
{"text": "Your training text here."}
{"text": "Another training example."}
```

### 2. Configure Training

Edit `configs/lora_gpt2.yaml` or create your own:

```yaml
model:
  model_name_or_path: "gpt2"

data:
  train_file: "data/train.jsonl"
  validation_file: "data/val.jsonl"
  max_length: 512

lora:
  use_lora: true
  lora_r: 8
  lora_alpha: 16

train:
  output_dir: "./outputs/gpt2-lora"
  num_train_epochs: 3
  per_device_train_batch_size: 4
  learning_rate: 5e-4
```

### 3. Train

Using accelerate (recommended):

```bash
accelerate launch --num_processes=1 --mixed_precision=fp16 \
  -m nmt_gpt2.train --config configs/lora_gpt2.yaml
```

Or with the wrapper script:

```bash
bash scripts/train_lora.sh --config configs/lora_gpt2.yaml
```

Or with CLI overrides:

```bash
python -m nmt_gpt2.train \
  --model_name_or_path gpt2 \
  --train_file data/train.jsonl \
  --validation_file data/val.jsonl \
  --output_dir ./outputs/my-model
```

### 4. Evaluate

```bash
python -m nmt_gpt2.eval \
  --model_path ./outputs/gpt2-lora \
  --adapter_path ./outputs/gpt2-lora \
  --test_file data/test.jsonl \
  --merged
```

### 5. Run Inference

```bash
# With merged model
python -m nmt_gpt2.infer \
  --model_path ./outputs/gpt2-lora \
  --merged \
  --prompt "Once upon a time"

# With base model + adapters
python -m nmt_gpt2.infer \
  --model_path gpt2 \
  --adapter_path ./outputs/gpt2-lora \
  --prompt "The future of AI is"

# Batch inference from file
python -m nmt_gpt2.infer \
  --model_path ./outputs/gpt2-lora \
  --merged \
  --prompt_file prompts.txt \
  --max_new_tokens 200
```

## Configuration

### Model Config

```yaml
model:
  model_name_or_path: "gpt2"  # Any HF causal LM
  torch_dtype: "float16"      # float32, float16, bfloat16
  device_map: "auto"          # auto, balanced, or None
```

### LoRA Config

```yaml
lora:
  use_lora: true
  lora_r: 8                   # Rank (higher = more parameters)
  lora_alpha: 16              # Alpha scaling (typically 2*r)
  lora_dropout: 0.05
  lora_target_modules: null   # Auto-detects: c_attn, c_proj for GPT-2
  lora_bias: "none"           # none, all, or lora_only
  merge_and_save: false       # Merge into base model on save
```

### Training Config

```yaml
train:
  output_dir: "./outputs/gpt2-lora"
  num_train_epochs: 3
  per_device_train_batch_size: 4
  gradient_accumulation_steps: 1
  learning_rate: 5e-4
  lr_scheduler_type: "cosine"
  warmup_steps: 100
  fp16: true                  # Mixed precision
  gradient_checkpointing: false
  report_to: ["tensorboard"]  # or ["wandb"]
```

## QLoRA (4-bit Quantized LoRA)

Enable QLoRA for training on limited hardware:

```yaml
lora:
  load_in_4bit: true
  bnb_4bit_compute_dtype: "float16"
  bnb_4bit_quant_type: "nf4"
  bnb_4bit_use_double_quant: true
```

Requires `bitsandbytes`: `pip install bitsandbytes>=0.41.0`

## Loading LoRA Adapters

### Option 1: Load Base Model + Adapters

```python
from nmt_gpt2.lora import load_lora_adapter
from nmt_gpt2.config import Config

model = load_lora_adapter(
    model_name_or_path="gpt2",
    adapter_path="./outputs/gpt2-lora",
    config=Config()
)
```

### Option 2: Use PEFT Directly

```python
from transformers import AutoModelForCausalLM
from peft import PeftModel

base_model = AutoModelForCausalLM.from_pretrained("gpt2")
model = PeftModel.from_pretrained(base_model, "./outputs/gpt2-lora")
model = model.merge_and_unload()  # Optionally merge
```

### Option 3: Load Merged Model

If `merge_and_save: true` was set during training:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("./outputs/gpt2-lora")
tokenizer = AutoTokenizer.from_pretrained("./outputs/gpt2-lora")
```

## Supported Models

The library automatically detects target modules for common architectures:

- **GPT-2**: `c_attn`, `c_proj`, `c_fc`
- **GPT-Neo/NeoX**: `query_key_value`, `dense`, `dense_h_to_4h`
- **Llama**: `q_proj`, `v_proj`, `k_proj`, `o_proj`, `gate_proj`, etc.
- **Others**: Falls back to common projection layers

To manually specify modules:

```yaml
lora:
  lora_target_modules: ["q_proj", "v_proj"]
```

## Makefile Commands

```bash
make help          # Show all commands
make install       # Install package
make format        # Format code
make lint          # Lint code
make clean         # Clean outputs
make validate-config CONFIG=configs/lora_gpt2.yaml
```

## Distributed Training

### Multi-GPU with Accelerate

```bash
accelerate config  # First-time setup
accelerate launch -m nmt_gpt2.train --config configs/lora_gpt2.yaml
```

### With Specific Settings

```bash
accelerate launch \
  --num_processes=4 \
  --mixed_precision=bf16 \
  --multi_gpu \
  -m nmt_gpt2.train \
  --config configs/lora_gpt2.yaml
```

### DeepSpeed

Configure DeepSpeed in YAML:

```yaml
train:
  deepspeed: "configs/deepspeed/zero2.json"
```

## Logging

### TensorBoard

```bash
tensorboard --logdir ./outputs/gpt2-lora/runs
```

### Weights & Biases

Add `wandb` to config:

```yaml
train:
  report_to: ["wandb"]
```

Or set environment variable:

```bash
export WANDB_PROJECT="my-lora-training"
python -m nmt_gpt2.train --config configs/lora_gpt2.yaml
```

## Troubleshooting

### Out of Memory

- Reduce `per_device_train_batch_size`
- Enable gradient accumulation: `gradient_accumulation_steps: 4`
- Use QLoRA: set `load_in_4bit: true`
- Enable gradient checkpointing: `gradient_checkpointing: true`

### Slow Training

- Use mixed precision: `fp16: true` (GPU only)
- Increase `per_device_train_batch_size`
- Use `dataloader_num_workers: 4`
- Enable flash attention if supported: `use_flash_attention: true`

### Poor Generation Quality

- Increase `num_train_epochs`
- Adjust learning rate (try 1e-4 to 5e-4)
- Increase rank: `lora_r: 16` or higher
- Ensure adequate training data

## Project Structure

```
NMT-GPT-2/
├── configs/
│   └── lora_gpt2.yaml       # Example configuration
├── scripts/
│   └── train_lora.sh        # Training wrapper
├── src/
│   └── nmt_gpt2/
│       ├── __init__.py
│       ├── config.py        # Configuration dataclasses
│       ├── data.py          # Dataset loading & preprocessing
│       ├── lora.py          # LoRA setup & utilities
│       ├── train.py         # Training entrypoint
│       ├── eval.py          # Evaluation script
│       └── infer.py         # Inference script
├── .github/workflows/
│   └── ci.yml              # CI/CD pipeline
├── requirements.txt
├── pyproject.toml
├── Makefile
└── README.md
```

## References

- [LoRA Paper](https://arxiv.org/abs/2106.09685)
- [PEFT Library](https://github.com/huggingface/peft)
- [QLoRA Paper](https://arxiv.org/abs/2305.14314)

## License

MIT

---

**Note**: This project is designed for production use with proper error handling, logging, and flexibility. Feel free to adapt the configs and scripts for your specific use case.