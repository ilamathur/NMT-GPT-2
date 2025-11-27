# NMT-GPT-2 with LoRA

Neural Machine Translation with GPT-2 using LoRA (Low-Rank Adaptation) for efficient fine-tuning.

This project implements a parameter-efficient approach to fine-tune GPT-2 models for neural machine translation tasks using LoRA. Instead of fine-tuning all model parameters, LoRA adds small trainable rank decomposition matrices to the model, reducing trainable parameters by up to 10,000x while maintaining comparable performance.

## Features

- **LoRA Implementation**: Efficient low-rank adaptation for GPT-2 models
- **Parameter Efficient**: Train only 0.1-1% of model parameters
- **Flexible Configuration**: YAML-based configuration for easy experimentation
- **Memory Efficient**: Smaller checkpoints (only LoRA weights saved)
- **Easy to Use**: Simple training and inference scripts
- **Multi-Language Support**: Configurable for any language pair

## What is LoRA?

LoRA (Low-Rank Adaptation) is a technique that freezes pre-trained model weights and injects trainable rank decomposition matrices into each layer. For a pre-trained weight matrix W, LoRA represents the weight update with two low-rank matrices:

```
W' = W + BA
```

Where:
- W is the frozen pre-trained weight matrix (d × k)
- B is a trainable matrix (d × r)
- A is a trainable matrix (r × k)
- r << min(d, k) is the rank

This dramatically reduces the number of trainable parameters while maintaining model quality.

## Installation

### Requirements
- Python 3.8+
- PyTorch 2.0+
- CUDA (optional, for GPU support)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/NMT-GPT-2.git
cd NMT-GPT-2
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

Or install in development mode:
```bash
pip install -e .
```

## Project Structure

```
NMT-GPT-2/
├── README.md
├── requirements.txt
├── setup.py
├── config.yaml              # Configuration file
├── train.py                 # Training script
├── inference.py             # Inference script
├── src/
│   ├── models/
│   │   ├── lora.py         # LoRA layer implementation
│   │   └── gpt2_lora.py    # GPT-2 with LoRA integration
│   ├── training/
│   │   └── train.py        # Training utilities
│   └── data/
│       └── loader.py       # Data loading utilities
├── checkpoints/            # Saved model checkpoints
└── data/                   # Training data
```

## Quick Start

### 1. Prepare Your Data

Create training data in JSONL format:
```json
{"source": "Hello, how are you?", "target": "Hallo, wie geht es dir?"}
{"source": "Good morning!", "target": "Guten Morgen!"}
```

Or create sample data for testing:
```bash
python train.py --create-sample-data --sample-data-path data/sample_train.jsonl --num-samples 100
```

### 2. Configure Training

Edit `config.yaml` to set your preferences:
- Model size (gpt2, gpt2-medium, gpt2-large, gpt2-xl)
- LoRA parameters (rank, alpha, dropout)
- Training hyperparameters
- Data paths and languages

### 3. Train the Model

```bash
python train.py --config config.yaml
```

To resume training from a checkpoint:
```bash
python train.py --config config.yaml --resume checkpoints/checkpoint-1000
```

### 4. Run Inference

Single translation:
```bash
python inference.py --checkpoint checkpoints/best_model --source "Hello, how are you?"
```

Interactive mode:
```bash
python inference.py --checkpoint checkpoints/best_model --interactive
```

## Configuration

### LoRA Parameters

Key LoRA hyperparameters in `config.yaml`:

```yaml
lora:
  rank: 8              # Rank of low-rank matrices (r)
  alpha: 16            # Scaling factor (typically 2*rank)
  dropout: 0.1         # Dropout for LoRA layers
  target_modules:      # Which layers to apply LoRA to
    - "c_attn"        # Attention QKV projections
    - "c_proj"        # Attention output projection
    - "c_fc"          # MLP first layer
```

**Rank (r)**: Controls the number of trainable parameters. Typical values:
- r=4: Very parameter efficient, may sacrifice some quality
- r=8: Good balance (default)
- r=16: Higher quality, more parameters
- r=32: Approaches full fine-tuning quality

**Alpha**: Scaling factor, typically set to 2*rank. Controls the magnitude of LoRA updates.

### Training Parameters

```yaml
training:
  num_train_epochs: 3
  per_device_train_batch_size: 8
  gradient_accumulation_steps: 4
  learning_rate: 5e-4
  warmup_steps: 500
```

## Usage Examples

### Training on Custom Data

1. Prepare your parallel corpus:
```python
# data/train.jsonl
{"source": "The cat is on the mat.", "target": "Die Katze ist auf der Matte."}
{"source": "I love programming.", "target": "Ich liebe Programmierung."}
```

2. Update `config.yaml`:
```yaml
data:
  train_file: "data/train.jsonl"
  val_file: "data/val.jsonl"
  source_lang: "en"
  target_lang: "de"
```

3. Train:
```bash
python train.py
```

### Using Different Model Sizes

To use a larger GPT-2 model, update `config.yaml`:

```yaml
model:
  name: "gpt2-medium"  # Options: gpt2, gpt2-medium, gpt2-large, gpt2-xl
```

Larger models require more VRAM but provide better translation quality.

### Inference with Custom Parameters

```bash
python inference.py \
  --checkpoint checkpoints/best_model \
  --source "Hello, world!" \
  --num-beams 5 \
  --temperature 0.7 \
  --max-length 128
```

## Performance

### Parameter Efficiency

Example for GPT-2 base (117M parameters):

| Configuration | Trainable Parameters | Percentage | Checkpoint Size |
|--------------|---------------------|------------|----------------|
| Full Fine-tuning | 117M | 100% | ~450MB |
| LoRA (r=4) | ~300K | 0.25% | ~1.2MB |
| LoRA (r=8) | ~600K | 0.5% | ~2.4MB |
| LoRA (r=16) | ~1.2M | 1.0% | ~4.8MB |

### Memory Usage

LoRA significantly reduces memory requirements:
- Only LoRA parameters require gradients
- Smaller optimizer states
- Can train larger models on limited hardware

## Advanced Usage

### Programmatic API

```python
from src.models.gpt2_lora import GPT2LoRAForTranslation, GPT2LoRAConfig
from transformers import GPT2Tokenizer

# Create LoRA config
lora_config = GPT2LoRAConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.1,
)

# Initialize model
model = GPT2LoRAForTranslation(
    model_name_or_path="gpt2",
    lora_config=lora_config,
)

# Print parameter statistics
model.print_trainable_parameters()

# Save only LoRA weights
model.save_lora_weights("lora_weights.pt")

# Load LoRA weights
model.load_lora_weights("lora_weights.pt")
```

### Merging LoRA Weights

For inference, you can merge LoRA weights into the base model for faster computation:

```python
model.merge_lora_weights()
```

This eliminates the overhead of computing the low-rank adaptation during inference.

## Troubleshooting

### CUDA Out of Memory

If you encounter OOM errors:
1. Reduce `per_device_train_batch_size`
2. Increase `gradient_accumulation_steps`
3. Use a smaller model (gpt2 instead of gpt2-medium)
4. Reduce `max_source_length` and `max_target_length`

### Poor Translation Quality

If translations are poor:
1. Increase LoRA rank (r=16 or r=32)
2. Train for more epochs
3. Use more training data
4. Increase learning rate (try 1e-3)
5. Use a larger base model

## Paper Reference

LoRA: Low-Rank Adaptation of Large Language Models
- Paper: https://arxiv.org/abs/2106.09685
- Authors: Edward Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen

## License

MIT License

## Citation

If you use this code in your research, please cite:

```bibtex
@software{nmt_gpt2_lora,
  title = {NMT-GPT-2 with LoRA},
  author = {Your Name},
  year = {2024},
  url = {https://github.com/yourusername/NMT-GPT-2}
}
```

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Acknowledgments

- HuggingFace Transformers for GPT-2 implementation
- Microsoft for the LoRA technique
- PyTorch team for the deep learning framework
