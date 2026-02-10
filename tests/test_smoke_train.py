"""Smoke tests for GPT-2 fine-tuning pipeline.

Tests the training pipeline with minimal data and steps to verify:
1. Model loading works
2. Dataset loading works
3. LoRA application works
4. Prompt tuning application works
5. Training runs without errors
"""

import os
import sys
import tempfile
import unittest

import torch

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from peft import LoraConfig, PromptTuningConfig, PromptTuningInit, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data.build_dataset import (
    create_synthetic_dataset,
    prepare_causal_lm_dataset,
    prepare_instruction_dataset,
    tokenize_causal_lm,
    tokenize_instruction_dataset,
)
from src.data.collators import CausalLMCollator, InstructionSFTCollator


class TestDatasetPipeline(unittest.TestCase):
    """Test dataset loading and processing."""

    def test_synthetic_dataset_creation(self):
        """Test synthetic dataset creation."""
        dataset = create_synthetic_dataset(mode="causal_lm", num_samples=10)
        self.assertEqual(len(dataset), 10)
        self.assertIn("text", dataset.column_names)

    def test_instruction_dataset_creation(self):
        """Test instruction dataset creation."""
        dataset = create_synthetic_dataset(mode="instruction", num_samples=10)
        self.assertEqual(len(dataset), 10)
        self.assertIn("prompt", dataset.column_names)
        self.assertIn("response", dataset.column_names)

    def test_causal_lm_tokenization(self):
        """Test causal LM tokenization."""
        dataset = create_synthetic_dataset(mode="causal_lm", num_samples=10)
        tokenizer = AutoTokenizer.from_pretrained("gpt2")

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        dataset = prepare_causal_lm_dataset(dataset)
        tokenized = tokenize_causal_lm(dataset, tokenizer, max_length=128)

        self.assertIn("input_ids", tokenized.column_names)
        self.assertIn("attention_mask", tokenized.column_names)
        self.assertLessEqual(max(len(ids) for ids in tokenized["input_ids"]), 128)

    def test_instruction_tokenization(self):
        """Test instruction dataset tokenization."""
        dataset = create_synthetic_dataset(mode="instruction", num_samples=10)
        tokenizer = AutoTokenizer.from_pretrained("gpt2")

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        dataset = prepare_instruction_dataset(dataset)
        tokenized = tokenize_instruction_dataset(
            dataset, tokenizer, max_length=128, special_tokens={"sep": "\n\n###\n\n"}
        )

        self.assertIn("input_ids", tokenized.column_names)
        self.assertIn("attention_mask", tokenized.column_names)


class testDataCollators(unittest.TestCase):
    """Test data collators."""

    def setUp(self):
        """Set up tokenizer and sample data."""
        self.tokenizer = AutoTokenizer.from_pretrained("gpt2")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Create sample features
        self.sample_features = [
            {
                "input_ids": self.tokenizer.encode("Hello world", truncation=True, max_length=20),
            }
        ]

    def test_causal_lm_collator(self):
        """Test causal LM collator."""
        collator = CausalLMCollator(tokenizer=self.tokenizer)
        batch = collator(self.sample_features)

        self.assertIn("input_ids", batch)
        self.assertIn("attention_mask", batch)
        self.assertIn("labels", batch)
        self.assertEqual(batch["input_ids"].shape, batch["labels"].shape)

    def test_instruction_sft_collator(self):
        """Test instruction SFT collator with masking."""
        collator = InstructionSFTCollator(
            tokenizer=self.tokenizer, response_template="### Response:"
        )

        # Create features with prompt + response
        text = "Question: What is AI?\n\n### Response:\nAI is artificial intelligence."
        features = [{"input_ids": self.tokenizer.encode(text, truncation=True, max_length=50)}]

        batch = collator(features)

        self.assertIn("labels", batch)
        # Some tokens should be masked (-100)
        self.assertTrue(torch.any(batch["labels"] == -100))
        # Some tokens should not be masked
        self.assertTrue(torch.any(batch["labels"] != -100))


class TestLoRAApplication(unittest.TestCase):
    """Test LoRA application to GPT-2."""

    def setUp(self):
        """Set up model."""
        self.model = AutoModelForCausalLM.from_pretrained("gpt2")

    def test_lora_config(self):
        """Test LoRA configuration."""
        config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=["c_attn", "c_proj"],
        )

        self.assertEqual(config.r, 8)
        self.assertEqual(config.lora_alpha, 16)

    def test_lora_application(self):
        """Test applying LoRA to model."""
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=["c_attn"],
        )

        model_with_lora = get_peft_model(self.model, lora_config)

        # Check that some parameters are trainable
        trainable_params = sum(p.numel() for p in model_with_lora.parameters() if p.requires_grad)
        all_params = sum(p.numel() for p in model_with_lora.parameters())

        self.assertGreater(trainable_params, 0)
        self.assertLess(trainable_params, all_params)

        # Check that trainable parameters are a small fraction
        fraction = trainable_params / all_params
        self.assertLess(fraction, 0.1)  # Should be < 10% of parameters


class TestPromptTuning(unittest.TestCase):
    """Test prompt tuning application."""

    def setUp(self):
        """Set up model."""
        self.model = AutoModelForCausalLM.from_pretrained("gpt2")
        self.model_name = "gpt2"

    def test_prompt_tuning_config(self):
        """Test prompt tuning configuration."""
        config = PromptTuningConfig(
            task_type=TaskType.CAUSAL_LM,
            num_virtual_tokens=20,
            prompt_tuning_init=PromptTuningInit.TEXT,
            prompt_tuning_init_text="Classify if the sentiment is positive or negative.",
            tokenizer_name_or_path=self.model_name,
        )

        self.assertEqual(config.num_virtual_tokens, 20)

    def test_prompt_tuning_application(self):
        """Test applying prompt tuning to model."""
        peft_config = PromptTuningConfig(
            task_type=TaskType.CAUSAL_LM,
            num_virtual_tokens=20,
            prompt_tuning_init=PromptTuningInit.RANDOM,
            tokenizer_name_or_path=self.model_name,
        )

        model_with_pt = get_peft_model(self.model, peft_config)

        # Check parameter statistics
        trainable_params = sum(p.numel() for p in model_with_pt.parameters() if p.requires_grad)
        all_params = sum(p.numel() for p in model_with_pt.parameters())

        self.assertGreater(trainable_params, 0)
        self.assertLess(trainable_params, all_params)

        # For prompt tuning, trainable params should be very few (just embeddings)
        fraction = trainable_params / all_params
        self.assertLess(fraction, 0.001)  # Should be < 0.1% of parameters


class TestIntegration(unittest.TestCase):
    """Integration tests for minimal training loop."""

    def setUp(self):
        """Set up temporary directory."""
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        """Clean up temporary directory."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_minimal_lora_training(self):
        """Test a minimal training loop with LoRA."""
        # Skip on CPU if model is too large
        if not torch.cuda.is_available() and "gpt2-medium" in str(os.environ.get("MODEL", "")):
            self.skipTest("Skipping CPU test for large model")

        # Load model and tokenizer
        model = AutoModelForCausalLM.from_pretrained("gpt2")
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        tokenizer.pad_token = tokenizer.eos_token

        # Apply LoRA
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=4,
            lora_alpha=8,
            target_modules=["c_attn"],
        )
        model = get_peft_model(model, lora_config)

        # Create synthetic dataset
        dataset = create_synthetic_dataset(mode="causal_lm", num_samples=20)
        dataset = prepare_causal_lm_dataset(dataset)
        dataset = tokenize_causal_lm(dataset, tokenizer, max_length=64)

        # Collator
        collator = CausalLMCollator(tokenizer=tokenizer)

        # Optimizer
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

        # Minimal training loop
        model.train()
        batch = [dataset[i] for i in range(len(dataset))]
        batch = collator(batch)

        for _ in range(2):  # Just 2 steps
            optimizer.zero_grad()
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )
            loss = outputs.loss
            loss.backward()
            optimizer.step()

        # Check that loss is finite
        self.assertTrue(torch.isfinite(loss.item()))

    def test_minimal_prompt_tuning_training(self):
        """Test a minimal training loop with prompt tuning."""
        # Skip on CPU if model is too large
        if not torch.cuda.is_available() and "gpt2-medium" in str(os.environ.get("MODEL", "")):
            self.skipTest("Skipping CPU test for large model")

        # Load model and tokenizer
        model = AutoModelForCausalLM.from_pretrained("gpt2")
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        tokenizer.pad_token = tokenizer.eos_token

        # Apply prompt tuning
        peft_config = PromptTuningConfig(
            task_type=TaskType.CAUSAL_LM,
            num_virtual_tokens=10,
            prompt_tuning_init=PromptTuningInit.RANDOM,
            tokenizer_name_or_path="gpt2",
        )
        model = get_peft_model(model, peft_config)

        # Create synthetic dataset
        dataset = create_synthetic_dataset(mode="causal_lm", num_samples=20)
        dataset = prepare_causal_lm_dataset(dataset)
        dataset = tokenize_causal_lm(dataset, tokenizer, max_length=64)

        # Collator
        collator = CausalLMCollator(tokenizer=tokenizer)

        # Optimizer
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        # Minimal training loop
        model.train()
        batch = [dataset[i] for i in range(len(dataset))]
        batch = collator(batch)

        for _ in range(2):  # Just 2 steps
            optimizer.zero_grad()
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )
            loss = outputs.loss
            loss.backward()
            optimizer.step()

        # Check that loss is finite
        self.assertTrue(torch.isfinite(loss.item()))


def run_smoke_test():
    """Run all smoke tests."""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Add all test classes
    suite.addTests(loader.loadTestsFromTestCase(TestDatasetPipeline))
    suite.addTests(loader.loadTestsFromTestCase(testDataCollators))
    suite.addTests(loader.loadTestsFromTestCase(TestLoRAApplication))
    suite.addTests(loader.loadTestsFromTestCase(TestPromptTuning))
    suite.addTests(loader.loadTestsFromTestCase(TestIntegration))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_smoke_test()
    sys.exit(0 if success else 1)