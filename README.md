# GPT-2 PEFT Fine-Tuning Approaches

A comprehensive implementation demonstrating **Parameter-Efficient Fine-Tuning (PEFT)** methods for GPT-2. This repository focuses on modern techniques that enable fine-tuning large language models with minimal computational resources.

## 🎯 Supported PEFT Methods

This implementation focuses on **PEFT approaches only**, as per the project requirements:

### 1. LoRA (Low-Rank Adaptation)
- **What it does**: Adds trainable low-rank decomposition matrices to specific layers
- **Parameters trained**: ~0.1-1% of total model parameters
- **Best for**: General-purpose fine-tuning, task adaptation
- **Pros**: Minimal memory, fast training, easy to swap adapters
- **Script**: `src/finetune/peft_lora.py`

### 2. Prompt Tuning
- **What it does**: Learns continuous virtual tokens (soft prompts) prepended to input
- **Parameters trained**: ~0.001% of total model parameters (only prompt embeddings)
- **Best for**: Few-shot learning, task-specific prompts
- **Pros**: Extremely parameter-light, no model weight changes
- **Script**: `src/finetune/prompt_tuning.py`

## 📋 Table of Contents

- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage](#usage)
- [Configuration](#configuration)
- [Dataset Formats](#dataset-formats)
- [Examples](#examples)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)

## 🚀 Prerequisites

- Python 3.9+
- CUDA-capable GPU (recommended) or CPU (for testing only)
- 8GB+ GPU memory for GPT-2 medium, 4GB for GPT-2 small

## 📦 Installation

```bash
# Clone the repository
cd /home/user/workspace/NMT-GPT-2

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## 🏃 Quick Start

### Option 1: Run with Synthetic Data (Fastest)

Perfect for testing the pipeline without downloading real datasets:

```bash
# LoRA with synthetic data
bash scripts/run_lora.sh --synthetic --max_samples 50

# Prompt tuning with synthetic data
bash scripts/run_prompt_tuning.sh --synthetic --num_virtual_tokens 20
```

### Option 2: Run with Real Datasets

```bash
# LoRA fine-tuning on WikiText
bash scripts/run_lora.sh --max_samples 1000

# Prompt tuning on WikiText
bash scripts/run_prompt_tuning.sh --max_samples 1000
```

### Option 3: Use Python Directly

```bash
# LoRA fine-tuning
python -m src.finetune.peft_lora --config configs/lora_gpt2_small.yaml

# Prompt tuning
python -m src.finetune.prompt_tuning --config configs/prompt_tuning_gpt2_small.yaml
```

## 💻 Usage

### Method 1: Shell Scripts (Recommended)

Shell scripts provide easy entrypoints with sensible defaults:

```bash
# LoRA fine-tuning
bash scripts/run_lora.sh \
    --model gpt2 \
    --output_dir ./output/my_lora_run \
    --max_samples 500 \
    --synthetic  # Use synthetic data for quick testing

# Prompt tuning
bash scripts/run_prompt_tuning.sh \
    --model gpt2 \
    --num_virtual_tokens 20 \
    --output_dir ./output/my_prompt_run \
    --synthetic
```

### Method 2: Python Module

```bash
# With config file
python -m src.finetune.peft_lora --config configs/lora_gpt2_small.yaml

# With command-line overrides
python -m src.finetune.peft_lora \
    --model_name_or_path gpt2 \
    --dataset_name wikitext \
    --max_length 512 \
    --num_train_epochs 3 \
    --learning_rate 0.0005 \
    --lora_r 8 \
    --lora_alpha 16 \
    --output_dir ./output/lora_experiment
```

### Method 3: Using YAML Config Files

Create a custom config file based on the templates in `configs/`:

```yaml
# configs/my_experiment.yaml
model:
  model_name_or_path: "gpt2-medium"

data:
  dataset_name: "wikitext"
  mode: "causal_lm"
  max_length: 512
  use_synthetic: false
  max_samples: 1000

training:
  output_dir: "./output/my_experiment"
  num_train_epochs: 3
  per_device_train_batch_size: 4
  learning_rate: 0.0005

lora:
  use_lora: true
  r: 16
  lora_alpha: 32
  target_modules:
    - "c_attn"
    - "c_proj"
```

Then run:

```bash
python -m src.finetune.peft_lora --config configs/my_experiment.yaml
```

## ⚙️ Configuration

### LoRA Configuration

| Parameter | Description | Default | Recommended Range |
|-----------|-------------|---------|-------------------|
| `r` | LoRA rank (lower = fewer params) | 8 | 4-64 |
| `lora_alpha` | LoRA scaling (typically 2× r) | 16 | 8-128 |
| `lora_dropout` | Dropout for LoRA layers | 0.05 | 0.0-0.1 |
| `target_modules` | Which modules to adapt | `c_attn, c_proj` | See below |

**Target Modules Options**:
- `c_attn`: Combined QKV projection layer (recommended for GPT-2)
- `c_proj`: Output projection layer
- `c_fc`: Feed-forward input layer
- Use `["c_attn"]` for minimal adaptation
- Use `["c_attn", "c_proj"]` for balanced adaptation
- Use `["c_attn", "c_proj", "c_fc"]` for maximum adaptation

### Prompt Tuning Configuration

| Parameter | Description | Default | Recommended Range |
|-----------|-------------|---------|-------------------|
| `num_virtual_tokens` | Soft prompt length | 20 | 10-100 |
| `prompt_tuning_init` | Initialization method | `text` | `text` or `random` |
| `prompt_tuning_init_text` | Text for initialization | Task-specific | Any relevant text |

## 📁 Dataset Formats

### Format 1: Causal Language Modeling

For standard text continuation (e.g., continued pretraining):

```json
[
    {"text": "This is the first document text..."},
    {"text": "This is the second document text..."}
]
```

Or load directly from Hugging Face:

```bash
# Examples
python -m src.finetune.peft_lora --dataset_name wikitext --dataset_format hf
python -m src.finetune.peft_lora --dataset_name allenai/c4 --dataset_format hf
```

### Format 2: Instruction/Data (SFT)

For instruction-following tasks:

```json
[
    {"prompt": "What is the capital of France?", "response": "Paris."},
    {"prompt": "Explain machine learning.", "response": "Machine learning is..."}
]
```

Or alternative field names:

```json
[
    {"input": "What is 2+2?", "output": "4."},
    {"question": "Who wrote Hamlet?", "answer": "William Shakespeare."}
]
```

Use with `--mode instruction`:

```bash
python -m src.finetune.peft_lora \
    --dataset_name path/to/data.json \
    --dataset_format json \
    --mode instruction
```

## 🎠 Examples

### Example 1: Quick LoRA Test (5 minutes)

```bash
bash scripts/run_lora.sh \
    --synthetic \
    --max_samples 50 \
    --output_dir ./output/quick_lora_test
```

### Example 2: LoRA on Real Dataset

```bash
# Fine-tune on WikiText (subset)
python -m src.finetune.peft_lora \
    --dataset_name wikitext \
    --max_samples 1000 \
    --num_train_epochs 2 \
    --lora_r 16 \
    --lora_alpha 32 \
    --learning_rate 0.0005 \
    --output_dir ./output/wikitext_lora
```

### Example 3: Prompt Tuning Experiment

```bash
# Try different prompt lengths
bash scripts/run_prompt_tuning.sh \
    --num_virtual_tokens 30 \
    --synthetic \
    --output_dir ./output/prompt_len30

bash scripts/run_prompt_tuning.sh \
    --num_virtual_tokens 50 \
    --synthetic \
    --output_dir ./output/prompt_len50
```

### Example 4: GPT-2 Medium with LoRA

```bash
python -m src.finetune.peft_lora \
    --model_name_or_path gpt2-medium \
    --synthetic \
    --per_device_train_batch_size 2 \
    --learning_rate 0.0003 \
    --output_dir ./output/lora_gpt2_medium
```

## 🧪 Testing

Run the smoke test suite to verify the installation:

```bash
# Run all tests
python -m pytest tests/test_smoke_train.py -v

# Run specific test
python -m pytest tests/test_smoke_train.py::TestLoRAApplication::test_lora_application -v

# Run with coverage
python -m pytest tests/test_smoke_train.py --cov=src --cov-report=html
```

The smoke tests verify:
- ✅ Dataset loading and tokenization
- ✅ Data collator functionality
- ✅ LoRA configuration and application
- ✅ Prompt tuning configuration and application
- ✅ Minimal training loops (2 steps)

## 📊 Output Structure

After training, you'll find:

```
output/
├── lora_gpt2_small/
│   ├── checkpoint-500/
│   │   ├── adapter_config.json
│   │   ├── adapter_model.safetensors
│   │   └── ...
│   ├── lora_adapter/
│   │   ├── adapter_config.json
│   │   └── adapter_model.safetensors
│   ├── merged_model/          # If merge_weights: true
│   │   ├── config.json
│   │   └── model.safetensors
│   ├── training.log
│   └── runs/                  # TensorBoard logs
└── prompt_tuning_gpt2_small/
    ├── checkpoint-1000/
    │   └── ...
    └── prompt_adapter/
        └── adapter_config.json
```

## 🔍 Monitoring Training

### TensorBoard

```bash
# View training logs
tensorboard --logdir output/lora_gpt2_small/runs
```

### Log Files

Training logs are saved to `{output_dir}/training.log` with detailed information:
- System configuration
- Model parameters
- Training progress
- Loss values

## 📝 Advanced Usage

### Custom Dataset Module

```python
from src.data.build_dataset import DatasetConfig, load_raw_dataset
from transformers import AutoTokenizer

# Load your custom dataset
config = DatasetConfig(
    dataset_name="path/to/your/data.json",
    dataset_format="json",
    max_samples=None
)
dataset = load_raw_dataset(config)

# Tokenize
tokenizer = AutoTokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

# Use with PEFT
# ... (see scripts for full examples)
```

### Loading Fine-Tuned Models for Inference

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# Load base model
base_model = AutoModelForCausalLM.from_pretrained("gpt2")
tokenizer = AutoTokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

# Load LoRA adapter (if using LoRA)
model = PeftModel.from_pretrained(base_model, "output/lora_gpt2_small/lora_adapter")

# Generate text
inputs = tokenizer("Once upon a time", return_tensors="pt")
outputs = model.generate(**inputs, max_length=100, do_sample=True)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

## 📚 Comparison of PEFT Methods

| Method | Parameters Trained | Memory | Speed | Best For |
|--------|-------------------|--------|-------|----------|
| LoRA (r=8) | ~0.5% | Low | Fast | General fine-tuning |
| LoRA (r=32) | ~2% | Medium | Fast | Complex tasks |
| Prompt Tuning (20 tokens) | ~0.05% | Very Low | Fast | Few-shot, task prompts |
| Prompt Tuning (100 tokens) | ~0.25% | Very Low | Fast | Rich task prompts |

**Recommendation**: Start with LoRA (r=8) for most tasks. Use prompt tuning for very few-shot scenarios or when you need many task-specific prompts.

## 🔧 Troubleshooting

### Out of Memory

```bash
# Reduce batch size
--per_device_train_batch_size 2

# Use gradient accumulation
--gradient_accumulation_steps 4

# Use smaller LoRA rank
--lora_r 4

# Mixed precision (automatic with bf16)
--bf16  # On Ampere+ GPUs
--fp16  # On older GPUs
```

### Slow Training

```bash
# Reduce training data for testing
--max_samples 100

# Reduce sequence length
--max_length 256

# Reduce epochs
--num_train_epochs 1
```

### Import Errors

```bash
# Ensure you're in the project root
cd /home/user/workspace/NMT-GPT-2

# Reinstall dependencies
pip install -r requirements.txt --upgrade
```

### CUDA Errors

```bash
# Check CUDA availability
python -c "import torch; print(torch.cuda.is_available())"

# Run on CPU (not recommended for real training)
# This will be very slow but works for testing
CUDA_VISIBLE_DEVICES="" python -m src.finetune.peft_lora --synthetic --max_samples 10
```

## 📖 Resources

- [PEFT Library Documentation](https://huggingface.co/docs/peft)
- [LoRA Paper](https://arxiv.org/abs/2106.09685)
- [Prompt Tuning Paper](https://arxiv.org/abs/2104.08691)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)

## 🤝 Contributing

This is a demonstration repository for exploring PEFT methods. Feel free to experiment and adapt the code for your needs!

## 📄 License

This code is provided for educational and research purposes.