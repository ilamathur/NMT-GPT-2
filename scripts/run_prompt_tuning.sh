#!/bin/bash
# Prompt tuning script for GPT-2

set -e  # Exit on error

# Default values
MODEL_NAME="gpt2"
CONFIG_FILE="configs/prompt_tuning_gpt2_small.yaml"
OUTPUT_DIR="./output/prompt_tuning_gpt2_small"
MAX_SAMPLES=null
USE_SYNTHETIC=false
NUM_VIRTUAL_TOKENS=20

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --model)
            MODEL_NAME="$2"
            shift 2
            ;;
        --config)
            CONFIG_FILE="$2"
            shift 2
            ;;
        --output_dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --max_samples)
            MAX_SAMPLES="$2"
            shift 2
            ;;
        --synthetic)
            USE_SYNTHETIC=true
            shift
            ;;
        --num_virtual_tokens)
            NUM_VIRTUAL_TOKENS="$2"
            shift 2
            ;;
        --help|-h)
            echo "Usage: bash run_prompt_tuning.sh [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --model MODEL_NAME        Model name (default: gpt2)"
            echo "  --config CONFIG_FILE      Path to config file"
            echo "  --output_dir DIR          Output directory"
            echo "  --max_samples NUM         Limit dataset size"
            echo "  --synthetic               Use synthetic dataset"
            echo "  --num_virtual_tokens N    Number of virtual tokens (default: 20)"
            echo "  --help, -h               Show this help message"
            echo ""
            echo "Examples:"
            echo "  bash scripts/run_prompt_tuning.sh"
            echo "  bash scripts/run_prompt_tuning.sh --model gpt2-medium --synthetic --num_virtual_tokens 30"
            echo "  bash scripts/run_prompt_tuning.sh --max_samples 100"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# Print command
echo "Running prompt tuning with configuration:"
echo "  Model: $MODEL_NAME"
echo "  Config: $CONFIG_FILE"
echo "  Output: $OUTPUT_DIR"
echo "  Max samples: $MAX_SAMPLES"
echo "  Synthetic data: $USE_SYNTHETIC"
echo "  Virtual tokens: $NUM_VIRTUAL_TOKENS"
echo ""
echo "========================================"

# Run training
python -m src.finetune.prompt_tuning \
    --config "$CONFIG_FILE" \
    --model_name_or_path "$MODEL_NAME" \
    --output_dir "$OUTPUT_DIR" \
    ${MAX_SAMPLES:+--max_samples "$MAX_SAMPLES"} \
    ${USE_SYNTHETIC:+--use_synthetic} \
    --num_virtual_tokens "$NUM_VIRTUAL_TOKENS"

echo ""
echo "========================================"
echo "Prompt tuning completed!"
echo "Model saved to: $OUTPUT_DIR"