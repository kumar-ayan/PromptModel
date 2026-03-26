"""
Dataset loading and preprocessing for prompt improvement (seq2seq).
Supports merging multiple CSVs with different column schemas.
"""

import pandas as pd
from torch.utils.data import Dataset
from transformers import AutoTokenizer


class PromptDataset(Dataset):
    """PyTorch Dataset for tokenized prompt-improvement pairs."""

    def __init__(self, input_encodings, target_encodings):
        self.input_encodings = input_encodings
        self.target_encodings = target_encodings

    def __len__(self):
        return len(self.input_encodings["input_ids"])

    def __getitem__(self, idx):
        return {
            "input_ids": self.input_encodings["input_ids"][idx],
            "attention_mask": self.input_encodings["attention_mask"][idx],
            "labels": self.target_encodings["input_ids"][idx],
        }


def _load_csv_pair(csv_path, input_col, target_col):
    """Load a CSV and return (inputs, targets) lists."""
    df = pd.read_csv(csv_path)
    print(f"  📄 {csv_path}: {len(df)} rows, columns={list(df.columns)}")

    if input_col not in df.columns:
        raise ValueError(f"Column '{input_col}' not in {csv_path}. Available: {list(df.columns)}")
    if target_col not in df.columns:
        raise ValueError(f"Column '{target_col}' not in {csv_path}. Available: {list(df.columns)}")

    df = df.dropna(subset=[input_col, target_col])
    inputs = df[input_col].astype(str).tolist()
    targets = df[target_col].astype(str).tolist()
    return inputs, targets


def _tokenize(texts, tokenizer, max_length, mask_pad=False):
    """Tokenize a list of texts. If mask_pad, replace pad ids with -100 for labels."""
    enc = tokenizer(
        texts,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )
    if mask_pad:
        enc["input_ids"][enc["input_ids"] == tokenizer.pad_token_id] = -100
    return enc


def load_and_prepare(data_cfg, model_name):
    """
    Load train/val CSVs, optionally merge extra data, tokenize, and return datasets.

    Returns:
        train_dataset, val_dataset, tokenizer
    """
    print("\n📂 Loading datasets...")

    # ── Load primary train set ────────────────────────────────
    train_inputs, train_targets = _load_csv_pair(
        data_cfg.train_csv, data_cfg.input_column, data_cfg.target_column
    )

    # ── Load primary validation set ───────────────────────────
    val_inputs, val_targets = _load_csv_pair(
        data_cfg.val_csv, data_cfg.input_column, data_cfg.target_column
    )

    # ── Optionally merge extra dataset ────────────────────────
    if data_cfg.use_extra_data and data_cfg.extra_csv:
        try:
            extra_inputs, extra_targets = _load_csv_pair(
                data_cfg.extra_csv, data_cfg.extra_input_column, data_cfg.extra_target_column
            )
            train_inputs.extend(extra_inputs)
            train_targets.extend(extra_targets)
            print(f"  ✅ Merged extra data → Total train: {len(train_inputs)}")
        except Exception as e:
            print(f"  ⚠️  Skipping extra data: {e}")

    print(f"\n✓ Final → Train: {len(train_inputs)}, Val: {len(val_inputs)}")

    # ── Add task prefix for T5 ────────────────────────────────
    train_inputs = [f"improve prompt: {t}" for t in train_inputs]
    val_inputs = [f"improve prompt: {t}" for t in val_inputs]

    # ── Tokenize ──────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    print(f"✓ Tokenizer loaded: {model_name}")

    train_input_enc = _tokenize(train_inputs, tokenizer, data_cfg.max_input_length)
    train_target_enc = _tokenize(train_targets, tokenizer, data_cfg.max_target_length, mask_pad=True)

    val_input_enc = _tokenize(val_inputs, tokenizer, data_cfg.max_input_length)
    val_target_enc = _tokenize(val_targets, tokenizer, data_cfg.max_target_length, mask_pad=True)

    train_dataset = PromptDataset(train_input_enc, train_target_enc)
    val_dataset = PromptDataset(val_input_enc, val_target_enc)

    return train_dataset, val_dataset, tokenizer
