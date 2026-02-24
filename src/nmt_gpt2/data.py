"""Data loading and preprocessing utilities."""

import os
from typing import Optional, Dict, Any, Union, List
from datasets import Dataset, load_dataset, DatasetDict
from transformers import AutoTokenizer, PreTrainedTokenizerBase
from torch.utils.data import Dataset as TorchDataset
import torch


class TextDataset(TorchDataset):
    """PyTorch Dataset for causal language modeling."""

    def __init__(
        self,
        texts: List[str],
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 512,
        pad_to_max_length: bool = False,
    ):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.pad_to_max_length = pad_to_max_length
        self._encode_texts()

    def _encode_texts(self) -> None:
        """Pre-encode all texts."""
        encodings = []
        for text in self.texts:
            encoding = self.tokenizer(
                text,
                truncation=True,
                max_length=self.max_length,
                padding="max_length" if self.pad_to_max_length else False,
                return_tensors=None,
            )
            encodings.append(encoding)
        self.encodings = encodings

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        encoding = self.encodings[idx]
        item = {key: torch.tensor(val) for key, val in encoding.items()}
        # For causal LM, labels are the same as input_ids
        item["labels"] = item["input_ids"].clone()
        return item


class DataCollatorForCausalLM:
    """Data collator for causal language modeling with padding."""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        pad_to_multiple_of: Optional[int] = None,
    ):
        self.tokenizer = tokenizer
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """Collate batch of features with padding."""
        batch = self.tokenizer.pad(
            features,
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )
        # Ensure labels are properly padded
        if "labels" in batch:
            batch["labels"] = batch["input_ids"].clone()
            # Set padding tokens in labels to -100 to ignore in loss
            padding_mask = batch["input_ids"] == self.tokenizer.pad_token_id
            batch["labels"][padding_mask] = -100
        return batch


def load_data(config: Any) -> Dict[str, Dataset]:
    """
    Load training and evaluation data.

    Args:
        config: Configuration dataclass

    Returns:
        Dictionary with 'train', 'validation', and optionally 'test' datasets
    """
    from nmt_gpt2.config import DataConfig

    data_config = config.data

    if data_config.dataset_name is not None:
        # Load from HuggingFace Hub
        dataset = load_dataset(
            data_config.dataset_name,
            data_config.dataset_config,
        )
    else:
        # Load from local files
        datasets = {}
        if data_config.train_file:
            train_ext = os.path.splitext(data_config.train_file)[1]
            datasets["train"] = load_dataset(
                train_ext[1:], data_files=data_config.train_file, split="train"
            )

        if data_config.validation_file:
            val_ext = os.path.splitext(data_config.validation_file)[1]
            datasets["validation"] = load_dataset(
                val_ext[1:], data_files=data_config.validation_file, split="train"
            )

        if data_config.test_file:
            test_ext = os.path.splitext(data_config.test_file)[1]
            datasets["test"] = load_dataset(
                test_ext[1:], data_files=data_config.test_file, split="train"
            )

        combined = DatasetDict(datasets)
        dataset = combined

    return dataset


def tokenize_dataset(
    dataset: Union[Dataset, DatasetDict],
    tokenizer: PreTrainedTokenizerBase,
    text_column: str = "text",
    max_length: int = 512,
    preprocessing_num_workers: int = 4,
    load_from_cache_file: bool = True,
) -> Union[Dataset, DatasetDict]:
    """
    Tokenize dataset for causal language modeling.

    Args:
        dataset: Dataset to tokenize
        tokenizer: Tokenizer to use
        text_column: Column name containing text
        max_length: Maximum sequence length
        preprocessing_num_workers: Number of workers for preprocessing
        load_from_cache_file: Whether to use cached tokenized data

    Returns:
        Tokenized dataset
    """

    def tokenize_function(examples):
        return tokenizer(
            examples[text_column],
            truncation=True,
            max_length=max_length,
            return_special_tokens_mask=True,
        )

    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        num_proc=preprocessing_num_workers,
        load_from_cache_file=load_from_cache_file,
        remove_columns=[text_column] if text_column in dataset.column_names else [],
        desc="Tokenizing dataset",
    )

    return tokenized_dataset


def process_dataset_for_clm(
    tokenized_dataset: Union[Dataset, DatasetDict],
) -> Union[Dataset, DatasetDict]:
    """
    Process tokenized dataset for causal language modeling.

    For CLM, we need to create labels (same as input_ids, with padding ignored).

    Args:
        tokenized_dataset: Tokenized dataset

    Returns:
        Processed dataset with labels
    """

    def add_labels(examples):
        labels = examples["input_ids"].copy()
        return {"labels": labels}

    processed_dataset = tokenized_dataset.map(
        add_labels,
        batched=True,
        desc="Adding labels",
    )

    return processed_dataset


def prepare_dataloaders(config: Any, tokenizer: PreTrainedTokenizerBase):
    """
    Prepare train and eval dataloaders from config.

    Args:
        config: Configuration dataclass
        tokenizer: Tokenizer to use

    Returns:
        Tuple of (tokenized_datasets, data_collator)
    """
    # Load raw data
    raw_datasets = load_data(config)

    # Tokenize
    tokenized_datasets = tokenize_dataset(
        raw_datasets,
        tokenizer,
        text_column=config.data.text_column,
        max_length=config.data.max_length,
        preprocessing_num_workers=config.data.preprocessing_num_workers,
        load_from_cache_file=config.data.load_from_cache_file,
    )

    # Process for CLM
    tokenized_datasets = process_dataset_for_clm(tokenized_datasets)

    # Create data collator
    data_collator = DataCollatorForCausalLM(
        tokenizer=tokenizer,
        pad_to_multiple_of=8 if tokenizer.pad_token is not None else None,
    )

    return tokenized_datasets, data_collator