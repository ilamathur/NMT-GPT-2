"""
Dataset loading and preprocessing utilities for NMT tasks.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from datasets import Dataset, DatasetDict, load_dataset
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizer, DataCollatorForLanguageModeling

logger = logging.getLogger(__name__)


class NMTDataset:
    """
    Dataset loader and processor for Neural Machine Translation tasks.
    """
    
    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        dataset_name: str = None,
        dataset_config: str = None,
        local_data_path: str = None,
        source_column: str = "source",
        target_column: str = "target",
        train_split: str = "train",
        validation_split: str = "validation",
        test_split: str = "test",
        source_lang: str = "en",
        target_lang: str = "fr",
        max_length: int = 128,
        prompt_template: str = "Translate {target_lang}:\n{source}\n",
        max_train_samples: int = None,
        preprocessing_num_workers: int = 4,
    ):
        """
        Initialize NMT dataset.
        
        Args:
            tokenizer: Pre-trained tokenizer
            dataset_name: Hugging Face dataset name
            dataset_config: Dataset configuration
            local_data_path: Path to local dataset (JSONL/CSV)
            source_column: Name of source text column
            target_column: Name of target text column
            train_split: Name of training split
            validation_split: Name of validation split
            test_split: Name of test split
            source_lang: Source language code
            target_lang: Target language code
            max_length: Maximum sequence length
            prompt_template: Template for formatting translation prompts
            max_train_samples: Limit training samples (for debugging)
            preprocessing_num_workers: Number of workers for preprocessing
        """
        self.tokenizer = tokenizer
        self.dataset_name = dataset_name
        self.dataset_config = dataset_config
        self.local_data_path = local_data_path
        self.source_column = source_column
        self.target_column = target_column
        self.train_split = train_split
        self.validation_split = validation_split
        self.test_split = test_split
        self.source_lang = source_lang
        self.target_lang = target_lang
        self.max_length = max_length
        self.prompt_template = prompt_template
        self.max_train_samples = max_train_samples
        self.preprocessing_num_workers = preprocessing_num_workers
        
        self.dataset: Optional[DatasetDict] = None
        
    def load(self) -> DatasetDict:
        """
        Load dataset from Hugging Face or local files.
        
        Returns:
            Loaded dataset
        """
        logger.info(f"Loading dataset...")
        
        if self.local_data_path:
            # Load from local file (JSONL or CSV)
            logger.info(f"Loading from local path: {self.local_data_path}")
            if self.local_data_path.endswith(".json") or self.local_data_path.endswith(".jsonl"):
                dataset = load_dataset("json", data_files=self.local_data_path)
            elif self.local_data_path.endswith(".csv"):
                dataset = load_dataset("csv", data_files=self.local_data_path)
            else:
                raise ValueError(f"Unsupported file format: {self.local_data_path}")
        else:
            # Load from Hugging Face Hub
            logger.info(f"Loading from HF Hub: {self.dataset_name}")
            dataset = load_dataset(
                self.dataset_name,
                self.dataset_config,
            )
        
        # Filter to keep only requested splits
        if self.train_split not in dataset:
            raise ValueError(f"Train split '{self.train_split}' not found in dataset")
        
        # Create dataset dict with requested splits
        splits = {self.train_split: dataset[self.train_split]}
        
        if self.validation_split and self.validation_split in dataset:
            splits[self.validation_split] = dataset[self.validation_split]
        
        if self.test_split and self.test_split in dataset:
            splits[self.test_split] = dataset[self.test_split]
        
        self.dataset = DatasetDict(splits)
        
        logger.info(f"Dataset loaded with splits: {list(self.dataset.keys())}")
        for split_name, split_data in self.dataset.items():
            logger.info(f"  {split_name}: {len(split_data)} examples")
        
        return self.dataset
    
    def format_prompt(self, source: str, target: str = None) -> str:
        """
        Format translation prompt from source and target texts.
        
        Args:
            source: Source text
            target: Target text (optional)
        
        Returns:
            Formatted prompt string
        """
        prompt = self.prompt_template.format(
            source=source,
            target_lang=self.target_lang,
        )
        
        if target is not None:
            prompt += target
        
        return prompt
    
    def preprocess_function(self, examples: Dict[str, List]) -> Dict[str, List]:
        """
        Tokenize and process examples for training.
        
        Args:
            examples: Batch of examples from dataset
        
        Returns:
            Tokenized examples with labels
        """
        # Extract source and target texts
        if self.local_data_path:
            # Local file with explicit column names
            sources = examples[self.source_column]
            targets = examples[self.target_column]
        else:
            # HF dataset - adapt based on dataset format
            sources = examples.get("translation", sources := [])
            targets = examples.get("translation", targets := [])
            
            if isinstance(sources[0], dict):
                # WMT-style format with language codes
                sources = [item[self.source_lang] for item in examples["translation"]]
                targets = [item[self.target_lang] for item in examples["translation"]]
            else:
                # Simple format
                sources = examples[self.source_column]
                targets = examples[self.target_column]
        
        # Format prompts
        full_texts = []
        target_starts = []
        
        for src, tgt in zip(sources, targets):
            prompt = self.format_prompt(src)
            full_text = self.format_prompt(src, tgt)
            target_start_idx = len(self.tokenizer.encode(prompt, add_special_tokens=False))
            
            full_texts.append(full_text)
            target_starts.append(target_start_idx)
        
        # Tokenize
        tokenized = self.tokenizer(
            full_texts,
            max_length=self.max_length,
            truncation=True,
            padding=False,  # We'll pad dynamically
            add_special_tokens=True,
        )
        
        # Create labels: mask source prompt tokens with -100
       
        labels = []
        for i in range(len(tokenized["input_ids"])):
            input_ids = tokenized["input_ids"][i]
            target_start = target_starts[i]
            
            # Create label array: -100 for source, actual IDs for target
            label = [-100] * len(input_ids)
            # Target comes after the prompt (account for special tokens)
            # Adjust target_start to account for special tokens
            if self.tokenizer.add_bos_token:
                target_start += 1  # Account for BOS token
            
            if target_start < len(input_ids):
                label[target_start:] = input_ids[target_start:]
            else:
                # Target was truncated, keep some of it for loss
                label[-10:] = input_ids[-10:]
            
            labels.append(label)
        
        tokenized["labels"] = labels
        
        return tokenized
    
    def process_dataset(self) -> DatasetDict:
        """
        Process the dataset: tokenize and prepare for training.
        
        Returns:
            Processed dataset
        """
        if self.dataset is None:
            self.load()
        
        logger.info("Preprocessing dataset...")
        
        # Select training samples if limited
        if self.max_train_samples and self.train_split in self.dataset:
            self.dataset[self.train_split] = self.dataset[self.train_split].select(
                range(min(self.max_train_samples, len(self.dataset[self.train_split])))
            )
            logger.info(f"Limited training to {self.max_train_samples} samples")
        
        # Process all splits
        processed_dataset = self.dataset.map(
            self.preprocess_function,
            batched=True,
            num_proc=self.preprocessing_num_workers,
            remove_columns=self.dataset[self.train_split].column_names,
            desc="Tokenizing dataset",
        )
        
        logger.info("Dataset preprocessing complete")
        
        return processed_dataset
    
    def get_data_collator(self) -> DataCollatorForLanguageModeling:
        """
        Get data collator for dynamic padding.
        
        Returns:
            Data collator
        """
        return DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,  # Causal LM, not masked language modeling
            pad_to_multiple_of=None,
        )


def load_nmt_dataset(
    tokenizer: PreTrainedTokenizer,
    config: Dict[str, Any],
) -> Tuple[DatasetDict, DataCollatorForLanguageModeling]:
    """
    Convenience function to load and process NMT dataset from config.
    
    Args:
        tokenizer: Pre-trained tokenizer
        config: Configuration dictionary with data settings
    
    Returns:
        Tuple of (processed dataset, data collator)
    """
    data_config = config.get("data", {})
    
    nmt_dataset = NMTDataset(
        tokenizer=tokenizer,
        dataset_name=data_config.get("dataset_name"),
        dataset_config=data_config.get("dataset_config"),
        local_data_path=data_config.get("local_data_path"),
        source_column=data_config.get("source_column", "source"),
        target_column=data_config.get("target_column", "target"),
        train_split=data_config.get("train_split", "train"),
        validation_split=data_config.get("validation_split", "validation"),
        test_split=data_config.get("test_split", "test"),
        source_lang=data_config.get("source_lang", "en"),
        target_lang=data_config.get("target_lang", "fr"),
        max_length=data_config.get("max_length", 128),
        prompt_template=data_config.get("prompt_template", "Translate {target_lang}:\n{source}\n"),
        max_train_samples=data_config.get("max_train_samples"),
        preprocessing_num_workers=data_config.get("preprocessing_num_workers", 4),
    )
    
    # Shuffle training split if configured
    if data_config.get("shuffle_dataset", False):
        nmt_dataset.load()
        nmt_dataset.dataset[nmt_dataset.train_split] = nmt_dataset.dataset[nmt_dataset.train_split].shuffle(seed=42)
    
    dataset = nmt_dataset.process_dataset()
    data_collator = nmt_dataset.get_data_collator()
    
    return dataset, data_collator


def create_simple_dataset(
    tokenizer: PreTrainedTokenizer,
    examples: List[Tuple[str, str]],
    max_length: int = 128,
    prompt_template: str = "Translate {target_lang}:\n{source}\n",
    target_lang: str = "fr",
) -> Dataset:
    """
    Create a simple dataset from a list of (source, target) pairs.
    Useful for quick testing and debugging.
    
    Args:
        tokenizer: Pre-trained tokenizer
        examples: List of (source, target) tuples
        max_length: Maximum sequence length
        prompt_template: Template for formatting prompts
        target_lang: Target language code
    
    Returns:
        Dataset ready for training
    """
    data = {
        "source": [src for src, tgt in examples],
        "target": [tgt for src, tgt in examples],
    }
    
    dataset = Dataset.from_dict(data)
    
    nmt_dataset = NMTDataset(
        tokenizer=tokenizer,
        local_data_path="dummy",
        max_length=max_length,
        prompt_template=prompt_template,
        target_lang=target_lang,
    )
    
    # Manually set the dataset
    nmt_dataset.dataset = DatasetDict({"train": dataset})
    
    return nmt_dataset.process_dataset()["train"]