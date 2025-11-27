"""
Data loading utilities for Neural Machine Translation with GPT-2.

Supports various translation datasets and formats.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import GPT2Tokenizer
from typing import Optional, List, Dict, Tuple, Union
import json
from pathlib import Path


class TranslationDataset(Dataset):
    """
    Dataset for sequence-to-sequence translation tasks.

    For GPT-2, we format translation as:
    "Translate English to German: [source] Translation: [target]"
    """
    def __init__(
        self,
        data_path: Optional[str],
        tokenizer: GPT2Tokenizer,
        max_source_length: int = 128,
        max_target_length: int = 128,
        source_lang: str = "en",
        target_lang: str = "de",
        source_texts: Optional[List[str]] = None,
        target_texts: Optional[List[str]] = None,
    ):
        """
        Args:
            data_path: Path to data file (jsonl, json, or txt format)
            tokenizer: GPT-2 tokenizer
            max_source_length: Maximum source sequence length
            max_target_length: Maximum target sequence length
            source_lang: Source language code
            target_lang: Target language code
            source_texts: Optional list of source texts (if not loading from file)
            target_texts: Optional list of target texts (if not loading from file)
        """
        self.tokenizer = tokenizer
        self.max_source_length = max_source_length
        self.max_target_length = max_target_length
        self.source_lang = source_lang
        self.target_lang = target_lang

        # Load data
        if source_texts is not None and target_texts is not None:
            self.source_texts = source_texts
            self.target_texts = target_texts
        elif data_path is not None:
            self.source_texts, self.target_texts = self.load_data(data_path)
        else:
            raise ValueError("Either data_path or (source_texts, target_texts) must be provided")

        # Create prompt template
        self.prompt_template = f"Translate {source_lang} to {target_lang}: {{source}} Translation: {{target}}"

    def load_data(self, data_path: str) -> Tuple[List[str], List[str]]:
        """
        Load translation pairs from file.

        Supported formats:
        - JSONL: Each line is {"source": "...", "target": "..."}
        - JSON: {"data": [{"source": "...", "target": "..."}, ...]}
        - TXT: Alternating lines of source and target
        """
        path = Path(data_path)
        source_texts = []
        target_texts = []

        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {data_path}")

        if path.suffix == '.jsonl':
            with open(path, 'r', encoding='utf-8') as f:
                for line in f:
                    item = json.loads(line)
                    source_texts.append(item['source'])
                    target_texts.append(item['target'])

        elif path.suffix == '.json':
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if isinstance(data, list):
                    for item in data:
                        source_texts.append(item['source'])
                        target_texts.append(item['target'])
                elif isinstance(data, dict) and 'data' in data:
                    for item in data['data']:
                        source_texts.append(item['source'])
                        target_texts.append(item['target'])

        elif path.suffix == '.txt':
            with open(path, 'r', encoding='utf-8') as f:
                lines = [line.strip() for line in f if line.strip()]
                source_texts = lines[::2]  # Even indices
                target_texts = lines[1::2]  # Odd indices

        else:
            raise ValueError(f"Unsupported file format: {path.suffix}")

        return source_texts, target_texts

    def __len__(self) -> int:
        return len(self.source_texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single training example.

        Returns:
            Dictionary with input_ids, attention_mask, and labels
        """
        source = self.source_texts[idx]
        target = self.target_texts[idx]

        # Format as prompt
        prompt = f"Translate {self.source_lang} to {self.target_lang}: {source} Translation: "
        full_text = prompt + target

        # Tokenize
        encoding = self.tokenizer(
            full_text,
            max_length=self.max_source_length + self.max_target_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt',
        )

        input_ids = encoding['input_ids'].squeeze()
        attention_mask = encoding['attention_mask'].squeeze()

        # Create labels (same as input_ids, but -100 for prompt tokens to ignore in loss)
        labels = input_ids.clone()

        # Find where the translation starts (after "Translation: ")
        prompt_encoding = self.tokenizer(
            prompt,
            add_special_tokens=False,
            return_tensors='pt',
        )
        prompt_length = prompt_encoding['input_ids'].shape[1]

        # Mask out prompt tokens in labels
        labels[:prompt_length] = -100

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels,
        }


def create_translation_dataloader(
    data_path: Optional[str],
    tokenizer: GPT2Tokenizer,
    batch_size: int = 8,
    max_source_length: int = 128,
    max_target_length: int = 128,
    source_lang: str = "en",
    target_lang: str = "de",
    shuffle: bool = True,
    num_workers: int = 0,
    source_texts: Optional[List[str]] = None,
    target_texts: Optional[List[str]] = None,
) -> DataLoader:
    """
    Create a DataLoader for translation data.

    Args:
        data_path: Path to data file
        tokenizer: GPT-2 tokenizer
        batch_size: Batch size
        max_source_length: Maximum source sequence length
        max_target_length: Maximum target sequence length
        source_lang: Source language code
        target_lang: Target language code
        shuffle: Whether to shuffle the data
        num_workers: Number of data loading workers
        source_texts: Optional list of source texts
        target_texts: Optional list of target texts

    Returns:
        DataLoader for translation data
    """
    dataset = TranslationDataset(
        data_path=data_path,
        tokenizer=tokenizer,
        max_source_length=max_source_length,
        max_target_length=max_target_length,
        source_lang=source_lang,
        target_lang=target_lang,
        source_texts=source_texts,
        target_texts=target_texts,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return dataloader


def prepare_sample_data(num_samples: int = 100) -> Tuple[List[str], List[str]]:
    """
    Create sample translation data for testing.

    Args:
        num_samples: Number of sample pairs to create

    Returns:
        Tuple of (source_texts, target_texts)
    """
    # Simple example pairs (English to German)
    examples = [
        ("Hello, how are you?", "Hallo, wie geht es dir?"),
        ("Good morning!", "Guten Morgen!"),
        ("Thank you very much.", "Vielen Dank."),
        ("I love learning languages.", "Ich liebe es, Sprachen zu lernen."),
        ("Where is the train station?", "Wo ist der Bahnhof?"),
        ("This is a beautiful day.", "Das ist ein schöner Tag."),
        ("Can you help me?", "Kannst du mir helfen?"),
        ("I would like a coffee, please.", "Ich hätte gerne einen Kaffee, bitte."),
        ("What time is it?", "Wie spät ist es?"),
        ("Have a nice day!", "Schönen Tag noch!"),
    ]

    source_texts = []
    target_texts = []

    for i in range(num_samples):
        src, tgt = examples[i % len(examples)]
        source_texts.append(src)
        target_texts.append(tgt)

    return source_texts, target_texts


def save_sample_data(output_path: str, num_samples: int = 100):
    """
    Save sample translation data to a file.

    Args:
        output_path: Path to save the data
        num_samples: Number of samples to generate
    """
    source_texts, target_texts = prepare_sample_data(num_samples)

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, 'w', encoding='utf-8') as f:
        for src, tgt in zip(source_texts, target_texts):
            item = {"source": src, "target": tgt}
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    print(f"Sample data saved to {output_path}")
