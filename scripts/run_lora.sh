#!/bin/bash
# LoRA fine-tuning script for GPT-2

set -e  # Exit on error

# Default values
MODEL_NAME="gpt2"
CONFIG_FILE="configs/lora_gpt2_small.yaml"
OUTPUT_DIR="./output/lora_gpt2_small"
MAX_SAMPLES=null
USE_SYNTHETIC=false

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
        --help|-h)
            echo "Usage: bash run_lora.sh [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --model MODEL_NAME        Model name (default: gpt2)"
            echo "  --config CONFIG_FILE      Path to config file"
            echo "  --output_dir DIR          Output directory"
            echo "  --max_samples NUM         Limit dataset size"
            echo "  --synthetic               Use synthetic dataset"
            echo "  --help, -h               Show this help message"
            echo ""
            echo "Examples:"
            echo "  bash scripts/run_lora.sh"
            echo "  bash scripts/run_lora.sh --model gpt2-medium --synthetic"
            echo "  bash scripts/run_lora.sh --config configs/lora_gpt2_small.yaml --max_samples 100"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# Build command
CMD="python -m src.finetune.peft_lora"

if [ "$CONFIG_FILE" != "null" ] && [ -f "$CONFIG_FILE" ]; then
    CMD="$CMD --config $CONFIG_FILE"
fi

# Add overrides
CMD="$CMD --model_name_or_path $MODEL_NAME"
CMD="$CMD --output_dir $OUTPUT_DIR"

if [ "$MAX_SAMPLES" != "null" ]; then
    CMD="$CMD --max_samples $MAX_SAMPLES"
fi

if [ "$USE_SYNTHETIC" = true ]; then
    CMD="$CMD --use_synthetic"
fi

# Print command
echo "Running LoRA fine-tuning with command:"
echo ""
echo "$CMD"
echo ""
echo "========================================"

# Run training
python -m src.finetune.peft_lora \
    --config "$CONFIG_FILE" \
    --model_name_or_path "$MODEL_NAME" \
    --output_dir "$OUTPUT_DIR" \
    ${MAX_SAMPLES:+--max_samples "$MAX_SAMPLES"} \
    ${USE_SYNTHETIC:+--use_synthetic}

echo ""
echo "========================================"
echo "LoRA fine-tuning completed!"
echo "Model saved to: $OUTPUT_DIR"