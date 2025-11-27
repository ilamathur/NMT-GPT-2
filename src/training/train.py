"""
Training script for GPT-2 with LoRA on Neural Machine Translation tasks.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import get_linear_schedule_with_warmup
from transformers import GPT2Tokenizer
from pathlib import Path
from tqdm import tqdm
import yaml
import json
from typing import Dict, Optional, Any
import os

from ..models.gpt2_lora import (
    GPT2LoRAForTranslation,
    GPT2LoRAConfig,
    print_trainable_parameters,
)
from ..data.loader import create_translation_dataloader


class Trainer:
    """
    Trainer class for GPT-2 with LoRA.
    """
    def __init__(
        self,
        model: GPT2LoRAForTranslation,
        tokenizer: GPT2Tokenizer,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        """
        Args:
            model: GPT-2 model with LoRA
            tokenizer: GPT-2 tokenizer
            train_dataloader: Training data loader
            val_dataloader: Validation data loader (optional)
            config: Training configuration
        """
        self.model = model
        self.tokenizer = tokenizer
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.config = config or {}

        # Training config
        self.output_dir = Path(self.config.get('output_dir', './checkpoints'))
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.num_epochs = self.config.get('num_train_epochs', 3)
        self.gradient_accumulation_steps = self.config.get('gradient_accumulation_steps', 1)
        self.max_grad_norm = self.config.get('max_grad_norm', 1.0)
        self.logging_steps = self.config.get('logging_steps', 10)
        self.save_steps = self.config.get('save_steps', 500)
        self.eval_steps = self.config.get('eval_steps', 500)

        # Device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.model.to(self.device)

        # Optimizer
        self.optimizer = self._create_optimizer()

        # Scheduler
        total_steps = len(train_dataloader) * self.num_epochs // self.gradient_accumulation_steps
        warmup_steps = self.config.get('warmup_steps', 500)
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )

        # Tracking
        self.global_step = 0
        self.best_val_loss = float('inf')
        self.train_losses = []
        self.val_losses = []

    def _create_optimizer(self) -> AdamW:
        """Create optimizer for LoRA parameters."""
        # Get only trainable parameters (LoRA parameters)
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]

        optimizer_config = self.config.get('optimizer', {})
        learning_rate = self.config.get('learning_rate', 5e-4)
        weight_decay = self.config.get('weight_decay', 0.01)

        optimizer = AdamW(
            trainable_params,
            lr=learning_rate,
            weight_decay=weight_decay,
            betas=optimizer_config.get('betas', (0.9, 0.999)),
            eps=optimizer_config.get('eps', 1e-8),
        )

        return optimizer

    def train_epoch(self, epoch: int) -> float:
        """
        Train for one epoch.

        Args:
            epoch: Current epoch number

        Returns:
            Average training loss for the epoch
        """
        self.model.model.train()
        total_loss = 0
        progress_bar = tqdm(self.train_dataloader, desc=f"Epoch {epoch + 1}/{self.num_epochs}")

        for step, batch in enumerate(progress_bar):
            # Move batch to device
            batch = {k: v.to(self.device) for k, v in batch.items()}

            # Forward pass
            outputs = self.model(
                input_ids=batch['input_ids'],
                attention_mask=batch['attention_mask'],
                labels=batch['labels'],
            )

            loss = outputs.loss / self.gradient_accumulation_steps
            loss.backward()

            total_loss += loss.item()

            # Update weights
            if (step + 1) % self.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()
                self.global_step += 1

                # Logging
                if self.global_step % self.logging_steps == 0:
                    avg_loss = total_loss / (step + 1)
                    progress_bar.set_postfix({'loss': f'{avg_loss:.4f}'})
                    self.train_losses.append(avg_loss)

                # Evaluation
                if self.val_dataloader and self.global_step % self.eval_steps == 0:
                    val_loss = self.evaluate()
                    print(f"\nStep {self.global_step} - Validation Loss: {val_loss:.4f}")

                    # Save best model
                    if val_loss < self.best_val_loss:
                        self.best_val_loss = val_loss
                        self.save_checkpoint('best_model')

                    self.model.model.train()

                # Save checkpoint
                if self.global_step % self.save_steps == 0:
                    self.save_checkpoint(f'checkpoint-{self.global_step}')

        avg_epoch_loss = total_loss / len(self.train_dataloader)
        return avg_epoch_loss

    def evaluate(self) -> float:
        """
        Evaluate on validation set.

        Returns:
            Average validation loss
        """
        if not self.val_dataloader:
            return float('inf')

        self.model.model.eval()
        total_loss = 0

        with torch.no_grad():
            for batch in tqdm(self.val_dataloader, desc="Evaluating"):
                batch = {k: v.to(self.device) for k, v in batch.items()}

                outputs = self.model(
                    input_ids=batch['input_ids'],
                    attention_mask=batch['attention_mask'],
                    labels=batch['labels'],
                )

                total_loss += outputs.loss.item()

        avg_loss = total_loss / len(self.val_dataloader)
        self.val_losses.append(avg_loss)
        return avg_loss

    def train(self):
        """Main training loop."""
        print("=" * 60)
        print("Starting training...")
        print("=" * 60)
        self.model.print_trainable_parameters()

        for epoch in range(self.num_epochs):
            print(f"\nEpoch {epoch + 1}/{self.num_epochs}")
            print("-" * 60)

            train_loss = self.train_epoch(epoch)
            print(f"Average training loss: {train_loss:.4f}")

            # Evaluate at end of epoch
            if self.val_dataloader:
                val_loss = self.evaluate()
                print(f"Validation loss: {val_loss:.4f}")

                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.save_checkpoint('best_model')

            # Save epoch checkpoint
            self.save_checkpoint(f'epoch-{epoch + 1}')

        print("\n" + "=" * 60)
        print("Training completed!")
        print(f"Best validation loss: {self.best_val_loss:.4f}")
        print("=" * 60)

        # Save final model
        self.save_checkpoint('final_model')
        self.save_training_stats()

    def save_checkpoint(self, name: str):
        """
        Save model checkpoint.

        Args:
            name: Name of the checkpoint
        """
        checkpoint_dir = self.output_dir / name
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Save LoRA weights only (much smaller)
        lora_path = checkpoint_dir / 'lora_weights.pt'
        self.model.save_lora_weights(str(lora_path))

        # Save training state
        state = {
            'global_step': self.global_step,
            'best_val_loss': self.best_val_loss,
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
        }
        torch.save(state, checkpoint_dir / 'training_state.pt')

        print(f"Checkpoint saved to {checkpoint_dir}")

    def load_checkpoint(self, checkpoint_dir: str):
        """
        Load model checkpoint.

        Args:
            checkpoint_dir: Path to checkpoint directory
        """
        checkpoint_dir = Path(checkpoint_dir)

        # Load LoRA weights
        lora_path = checkpoint_dir / 'lora_weights.pt'
        if lora_path.exists():
            self.model.load_lora_weights(str(lora_path))

        # Load training state
        state_path = checkpoint_dir / 'training_state.pt'
        if state_path.exists():
            state = torch.load(state_path)
            self.global_step = state['global_step']
            self.best_val_loss = state['best_val_loss']
            self.optimizer.load_state_dict(state['optimizer_state_dict'])
            self.scheduler.load_state_dict(state['scheduler_state_dict'])

        print(f"Checkpoint loaded from {checkpoint_dir}")

    def save_training_stats(self):
        """Save training statistics."""
        stats = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': self.best_val_loss,
            'total_steps': self.global_step,
        }

        stats_path = self.output_dir / 'training_stats.json'
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)

        print(f"Training statistics saved to {stats_path}")


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from YAML file.

    Args:
        config_path: Path to config file

    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def setup_training(config_path: str = 'config.yaml') -> Trainer:
    """
    Set up training components from configuration.

    Args:
        config_path: Path to configuration file

    Returns:
        Configured Trainer instance
    """
    # Load config
    config = load_config(config_path)

    # Initialize tokenizer
    model_name = config['model'].get('name', 'gpt2')
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)

    # Add pad token if not present
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Create LoRA config
    lora_config = GPT2LoRAConfig(
        r=config['lora']['rank'],
        lora_alpha=config['lora']['alpha'],
        lora_dropout=config['lora']['dropout'],
        target_modules=config['lora']['target_modules'],
        bias=config['lora']['bias'],
        merge_weights=config['lora']['merge_weights'],
    )

    # Initialize model
    model = GPT2LoRAForTranslation(
        model_name_or_path=model_name,
        lora_config=lora_config,
    )

    # Create dataloaders
    data_config = config['data']
    training_config = config['training']

    train_dataloader = create_translation_dataloader(
        data_path=data_config.get('train_file'),
        tokenizer=tokenizer,
        batch_size=training_config['per_device_train_batch_size'],
        max_source_length=data_config['max_source_length'],
        max_target_length=data_config['max_target_length'],
        source_lang=data_config['source_lang'],
        target_lang=data_config['target_lang'],
        shuffle=True,
        num_workers=training_config.get('dataloader_num_workers', 0),
    )

    val_dataloader = None
    if data_config.get('val_file'):
        val_dataloader = create_translation_dataloader(
            data_path=data_config['val_file'],
            tokenizer=tokenizer,
            batch_size=training_config['per_device_eval_batch_size'],
            max_source_length=data_config['max_source_length'],
            max_target_length=data_config['max_target_length'],
            source_lang=data_config['source_lang'],
            target_lang=data_config['target_lang'],
            shuffle=False,
            num_workers=training_config.get('dataloader_num_workers', 0),
        )

    # Create trainer
    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        config=training_config,
    )

    return trainer
