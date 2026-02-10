# NMT-GPT-2 PEFT Fine-Tuning

A comprehensive implementation demonstrating **Parameter-Efficient Fine-Tuning (PEFT)** methods for GPT-2. This repository focuses on modern techniques that enable fine-tuning large language models with minimal computational resources.

**Project**: `nmt-gpt2-peft` v0.1.0

> **Note**: This implementation focuses exclusively on PEFT approaches (LoRA and Prompt Tuning), making it suitable for exploration on limited hardware.

---

## 🎯 Supported PEFT Methods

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

---

## 📋 Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage](#usage)
- [Configuration](#configuration)
- [Dataset Formats](#dataset-formats)
- [Examples](#examples)
- [Testing](#testing)
- [Repo Structure](#repo-structure)
- [Monitoring Training](#monitoring-training)
- [Troubleshooting](#troubleshooting)
- [For More Details](#for-more-details)

---

## 📦 Installation

### Prerequisites
- Python 3.9+
- CUDA-capable GPU (recommended) or CPU (for testing only)
- 8GB+ GPU memory for GPT-2 medium, 4GB+ for GPT-2 small

### Install Dependencies

```bash
# Clone the repository
git clone <repository-url>
cd NMT-GPT-2

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install core dependencies
pip install -r requirements.txt

# Optional: Install pytest for running tests
pip install pytest
```

**Core Dependencies**:
- `torch>=2.0.0` - PyTorch ML framework
- `transformers>=4.35.0` - Hugging Face models/tokenizers
- `datasets>=2.14.0` - Hugging Face datasets
- `accelerate>=0.24.0` - Distributed training
- `peft>=0.6.0` - Parameter-efficient fine-tuning

**Optional** (included in requirements.txt):
- `wandb>=0.15.0` - Experiment tracking
- `tensorboard>=2.14.0` - Training visualization

---

## 🚀 Quick Start

### Option 1: Run with Synthetic Data (Fastest)

Perfect for testing the pipeline without downloading real datasets:

```bash
# LoRA with synthetic data (quick test)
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
# LoRA fine-tuning with config file
python -m src.finetune.peft_lora --config configs/lora_gpt2_small.yaml

# Prompt tuning with config file
python -m src.finetune.prompt_tuning --config configs/prompt_tuning_gpt2_small.yaml
```

---

## 💻 Usage

### Method 1: Shell Scripts (Recommended)

Shell scripts provide easy entrypoints with sensible defaults:

**LoRA Fine-Tuning**:
```bash
bash scripts/run_lora.sh \
    --model gpt2 \
    --output_dir ./output/my_lora_run \
    --max_samples 500 \
    --synthetic  # Use synthetic data for quick testing
```

**Prompt Tuning**:
```bash
bash scripts/run_prompt_tuning.sh \
    --model gpt2 \
    --num_virtual_tokens 20 \
    --output_dir ./output/my_prompt_run \
    --synthetic
```

**Script Options**:
- `--model MODEL_NAME` - GPT-2 variant (gpt2, gpt2-medium, gpt2-large)
- `--output_dir DIR` - Output directory for checkpoints
- `--max_samples NUM` - Limit dataset size for testing
- `--synthetic` - Use synthetic data instead of real dataset
- `--num_virtual_tokens N` - Soft prompt length (prompt tuning only)
- `--help` - Show all available options

### Method 2: Python Module with Command-Line Override

```bash
# LoRA fine-tuning
python -m src.finetune.peft_lora \
    --model_name_or_path gpt2 \
    --dataset_name wikitext \
    --max_length 512 \
    --num_train_epochs 3 \
    --learning_rate 0.0005 \
    --lora_r 8 \
    --lora_alpha 16 \
    --output_dir ./output/lora_experiment

# Prompt tuning
python -m src.finetune.prompt_tuning \
    --model_name_or_path gpt2 \
    --num_virtual_tokens 20 \
    --num_train_epochs 10 \
    --learning_rate 0.001 \
    --output_dir ./output/prompt_experiment
```

### Method 3: Using YAML Config Files

Create a custom config file based on templates in `configs/`:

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

---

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

---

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
python -m src.finetune.peft_lora \
    --dataset_name wikitext \
    --dataset_format hf

python -m src.finetune.peft_lora \
    --dataset_name allenai/c4 \
    --dataset_format hf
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

---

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

### Example 5: Compare PEFT Methods

Run the comparison script to see parameter efficiency:
```bash
python examples/quick_experiment.py
```

This will compare base model, LoRA, and Prompt Tuning on a tiny synthetic dataset.

### Example 6: Generate Text with Fine-Tuned Model

```bash
# Generate with base model
python examples/inference.py \
    --model_type base \
    --prompt "Once upon a time"

# Generate with LoRA adapter (after training)
python examples/inference.py \
    --model_type lora \
    --base_model gpt2 \
    --adapter_path ./output/lora_gpt2_small/checkpoint-500 \
    --prompt "The future of AI is"

# Generate with prompt tuning adapter (after training)
python examples/inference.py \
    --model_type prompt_tuning \
    --base_model gpt2 \
    --adapter_path ./output/prompt_tuning_gpt2_small/checkpoint-1000 \
    --prompt "Once upon a time
```

---

## 🧪 Testing

### Run Smoke Tests

```bash
# Using the shell script wrapper
bash scripts/run_smoke_test.sh

# Or run pytest directly (requires pytest installation)
python -m pytest tests/test_smoke_train.py -v

# Run specific test
python -m pytest tests/test_smoke_train.py::TestLoRAApplication::test_lora_application -v

# Run with coverage
python -m pytest tests/test_smoke_train.py --cov=src --cov-report=html
```

**Note**: `pytest` is not included in `requirements.txt`. Install it with `pip install pytest` if you want to run tests.

### What the Smoke Tests Verify
- ✅ Dataset loading and tokenization
- ✅ Data collator functionality
- ✅ LoRA configuration and application
- ✅ Prompt tuning configuration and application
- ✅ Minimal training loops (2 steps)

---

## 📊 Repo Structure

```
NMT-GPT-2/
├── configs/                              # YAML configuration files
│   ├── lora_gpt2_small.yaml            # LoRA config for GPT-2 small
│   └── prompt_tuning_gpt2_small.yaml   # Prompt tuning config for GPT-2 small
├── examples/                             # Example scripts and data
│   ├── inference.py                    # Generate text with fine-tuned models
│   ├── quick_experiment.py             # Compare PEFT methods side-by-side
│   ├── sample_data.json                # Instruction dataset example
│   └── sample_data_causal.json         # Causal LM dataset example
├── scripts/                              # Run scripts
│   ├── run_lora.sh                    # LoRA training entrypoint
│   ├── run_prompt_tuning.sh           # Prompt tuning entrypoint
│   └── run_smoke_test.sh              # Run validation tests
├── src/
│   ├── data/
│   │   ├── build_dataset.py           # Dataset loading and preprocessing
│   │   └── collators.py               # Data collators for different modes
│   ├── finetune/
│   │   ├── peft_lora.py               # LoRA fine-tuning script
│   │   └── prompt_tuning.py           # Prompt tuning script
│   └── utils/
│       ├── config.py                  # Configuration management
│       └── logging.py                 # Logging utilities
├── tests/
│   └── test_smoke_train.py            # Validation tests
├── IMPLEMENTATION_SUMMARY.md            # Detailed implementation notes
├── README.md                            # This file
├── pyproject.toml                       # Project config + linting settings
└── requirements.txt                     # Python dependencies
```

---

## 🔍 Monitoring Training

### TensorBoard

```bash
# View training logs (after running a job)
tensorboard --logdir output/lora_gpt2_small/runs
```

### Log Files

Training logs are saved to `{output_dir}/training.log` with detailed information:
- System configuration
- Model parameters
- Training progress
- Loss values

### Output Structure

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

---

## 📚 Parameter Efficiency Comparison

| Method | Parameters Trained | Memory | Speed | Best For |
|--------|-------------------|--------|-------|----------|
| LoRA (r=8) | ~0.5% | Low | Fast | General fine-tuning |
| LoRA (r=32) | ~2% | Medium | Fast | Complex tasks |
| Prompt Tuning (20 tokens) | ~0.05% | Very Low | Fast | Few-shot, task prompts |
| Prompt Tuning (100 tokens) | ~0.25% | Very Low | Fast | Rich task prompts |

**Recommendation**: Start with LoRA (r=8) for most tasks. Use prompt tuning for very few-shot scenarios or when you need many task-specific prompts.

---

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

### CPU-Only Training

```bash
# Check CUDA availability
python -c "import torch; print(torch.cuda.is_available())"

# Run on CPU (not recommended for real training - very slow)
CUDA_VISIBLE_DEVICES="" python -m src.finetune.peft_lora --synthetic --max_samples 10
```

### Import Errors

```bash
# Ensure you're in the project root
cd NMT-GPT-2

# Reinstall dependencies
pip install -r requirements.txt --upgrade

# If running as module from different directory, add to PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:/path nobody/workspace/NMT-GPT-2"
```

### Tokenizer Pad Token Note

GPT-2 does not have a padding token by default. The scripts automatically set:
```python
tokenizer.pad_token = tokenizer.eos_token
```

If you encounter tokenization issues, ensure this is set in your custom code.

---

## 🔗 For More Details

- **[IMPLEMENTATION_SUMMARY.md](IMPLEMENTATION_SUMMARY.md)** - Detailed implementation notes, design decisions, and parameter efficiency tables
- [PEFT Library Documentation](https://huggingface.co/docs/peft)
- [LoRA Paper](https://arxiv.org/abs/2106.09685)
- [Prompt Tuning Paper](https://arxiv.org/abs/2104.08691)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)

---

## 📄 License

This code is provided for educational and research purposes.

---

**Happy fine-tuning! 🚀**