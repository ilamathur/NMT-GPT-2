#!/bin/bash

# LoRA fine-tuning script wrapper

set -e

# Default values
CONFIG=""
MODEL_NAME=""
TRAIN_FILE=""
VALIDATION_FILE=""
OUTPUT_DIR=""

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --config)
            CONFIG="$2"
            shift 2
            ;;
        --model_name_or_path)
            MODEL_NAME="--model_name_or_path $2"
            shift 2
            ;;
        --train_file)
            TRAIN_FILE="--train_file $2"
            shift 2
            ;;
        --validation_file)
            VALIDATION_FILE="--validation_file $2"
            shift 2
            ;;
        --output_dir)
            OUTPUT_DIR="--output_dir $2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Launch training with accelerate
accelerate launch \
    --num_processes=1 \
    --mixed_precision=fp16 \
    -m nmt_gpt2.train \
    --config $CONFIG \
    $MODEL_NAME \
    $TRAIN_FILE \
    $VALIDATION_FILE \
    $OUTPUT_DIR

echo "Training complete!"