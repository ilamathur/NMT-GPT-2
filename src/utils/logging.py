"""Logging utilities for GPT-2 fine-tuning experiments.

Provides standardized logging, metrics tracking, and optional W&B integration.
"""

import logging
import os
import sys
from datetime import datetime
from typing import Dict, Optional

import torch


def setup_logger(
    name: str = "gpt2_finetune",
    log_file: Optional[str] = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Set up a logger with console and optional file handlers.

    Args:
        name: Logger name
        log_file: Optional path to log file
        level: Logging level

    Returns:
        Configured logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Avoid adding handlers multiple times
    if logger.handlers:
        return logger

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)

    # File handler
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)

    return logger


def log_system_info(logger: logging.Logger) -> None:
    """Log system and device information.

    Args:
        logger: Logger instance
    """
    logger.info("=" * 50)
    logger.info("System Information")
    logger.info("=" * 50)
    logger.info(f"PyTorch version: {torch.__version__}")
    logger.info(f"CUDA available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        logger.info(f"CUDA version: {torch.version.cuda}")
        logger.info(f"GPU count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            gpu_name = torch.cuda.get_device_name(i)
            gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1024**3
            logger.info(f"  GPU {i}: {gpu_name} ({gpu_memory:.1f} GB)")
    else:
        logger.info("Running on CPU")

    logger.info(f"Number of CPU cores: {os.cpu_count()}")
    logger.info("=" * 50)


def log_config(logger: logging.Logger, config: Dict) -> None:
    """Log configuration dictionary.

    Args:
        logger: Logger instance
        config: Configuration dictionary
    """
    logger.info("=" * 50)
    logger.info("Configuration")
    logger.info("=" * 50)
    for key, value in config.items():
        logger.info(f"{key}: {value}")
    logger.info("=" * 50)


class MetricsTracker:
    """Simple metrics tracker for training.

    Tracks metrics like loss, learning rate, and provides averaging over windows.
    """

    def __init__(self):
        self.metrics = {}
        self.counts = {}

    def update(self, metrics: Dict[str, float], count: int = 1) -> None:
        """Update metrics with new values.

        Args:
            metrics: Dictionary of metric name -> value
            count: Number of samples this batch represents
        """
        for key, value in metrics.items():
            if key not in self.metrics:
                self.metrics[key] = 0.0
                self.counts[key] = 0

            self.metrics[key] += value * count
            self.counts[key] += count

    def get_average(self, key: str) -> Optional[float]:
        """Get averaged value for a metric.

        Args:
            key: Metric name

        Returns:
            Averaged value or None if metric not tracked
        """
        if key not in self.metrics or self.counts[key] == 0:
            return None
        return self.metrics[key] / self.counts[key]

    def reset(self) -> None:
        """Reset all metrics."""
        self.metrics = {}
        self.counts = {}

    def get_all_averages(self) -> Dict[str, float]:
        """Get averaged values for all tracked metrics.

        Returns:
            Dictionary of metric name -> averaged value
        """
        return {
            key: self.metrics[key] / self.counts[key]
            for key in self.metrics.keys()
            if self.counts[key] > 0
        }


class WandBLogger:
    """Wrapper for Weights & Biases logging (optional).

    Only active if wandb is installed and initialized.
    """

    def __init__(self, project: str, name: Optional[str] = None, config: Optional[Dict] = None):
        """Initialize W&B logger.

        Args:
            project: W&B project name
            name: W&B run name
            config: Configuration dict to log
        """
        self.enabled = False
        self.run = None

        try:
            import wandb

            self.wandb = wandb
            self.enabled = True

            self.run = self.wandb.init(project=project, name=name, config=config)
            print("W&B logging initialized")
        except ImportError:
            print("wandb not installed. Skipping W&B logging.")
        except Exception as e:
            print(f"Failed to initialize W&B: {e}")

    def log(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        """Log metrics to W&B.

        Args:
            metrics: Dictionary of metric name -> value
            step: Optional step number
        """
        if self.enabled and self.run:
            self.wandb.log(metrics, step=step)

    def finish(self) -> None:
        """Finish W&B run."""
        if self.enabled and self.run:
            self.wandb.finish()


def format_time(seconds: float) -> str:
    """Format seconds into human-readable time string.

    Args:
        seconds: Number of seconds

    Returns:
        Formatted time string
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        seconds = seconds % 60
        return f"{minutes}m {seconds:.0f}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        return f"{hours}h {minutes}m"


def get_timestamp() -> str:
    """Get current timestamp as string.

    Returns:
        Timestamp string
    """
    return datetime.now().strftime("%Y%m%d_%H%M%S")