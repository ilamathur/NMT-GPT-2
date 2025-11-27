#!/usr/bin/env python3
"""
Main training script for GPT-2 with LoRA on Neural Machine Translation.

Usage:
    python train.py --config config.yaml
    python train.py --config config.yaml --resume checkpoints/checkpoint-1000
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.training.train import setup_training, load_config
from src.data.loader import save_sample_data


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train GPT-2 with LoRA for NMT')

    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to configuration file (default: config.yaml)'
    )

    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Path to checkpoint to resume from'
    )

    parser.add_argument(
        '--create-sample-data',
        action='store_true',
        help='Create sample data for testing'
    )

    parser.add_argument(
        '--sample-data-path',
        type=str,
        default='data/sample_train.jsonl',
        help='Path to save sample data (default: data/sample_train.jsonl)'
    )

    parser.add_argument(
        '--num-samples',
        type=int,
        default=100,
        help='Number of sample pairs to generate (default: 100)'
    )

    return parser.parse_args()


def main():
    """Main training function."""
    args = parse_args()

    # Create sample data if requested
    if args.create_sample_data:
        print(f"Creating sample data at {args.sample_data_path}...")
        save_sample_data(args.sample_data_path, args.num_samples)
        print("Sample data created successfully!")
        return

    # Load configuration
    print(f"Loading configuration from {args.config}...")
    config = load_config(args.config)

    # Setup trainer
    print("Setting up trainer...")
    trainer = setup_training(args.config)

    # Resume from checkpoint if specified
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(args.resume)

    # Start training
    print("\nStarting training...")
    trainer.train()

    print("\nTraining completed successfully!")


if __name__ == '__main__':
    main()
