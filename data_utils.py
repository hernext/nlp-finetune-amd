"""
Data loading utilities for NLP fine-tuning.

Supports:
- HuggingFace datasets (by name, e.g. "imdb")
- Local CSV files
- Local JSON files
"""

import os
import torch
from torch.utils.data import Dataset


class TextDataset(Dataset):
    """Simple dataset for tokenized text + labels."""

    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


class LMDataset(Dataset):
    """Dataset for causal language modeling (no labels, just input_ids)."""

    def __init__(self, encodings):
        self.encodings = encodings

    def __len__(self):
        return len(self.encodings["input_ids"])

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = item["input_ids"].clone()
        return item


def load_dataset_from_args(args, tokenizer):
    """
    Load train/val datasets based on args.

    Args:
        args: needs args.dataset, args.max_len
        tokenizer: HuggingFace tokenizer

    Returns:
        (train_dataset, val_dataset)
    """
    dataset_name = args.dataset
    max_len = getattr(args, "max_len", 256)

    if os.path.isfile(dataset_name):
        return load_local_dataset(dataset_name, tokenizer, max_len)
    else:
        return load_hf_dataset(dataset_name, tokenizer, max_len)


def load_hf_dataset(name: str, tokenizer, max_len: int):
    """Load a dataset from HuggingFace Hub."""
    from datasets import load_dataset

    print(f"Loading HF dataset: {name}")

    if name == "imdb":
        ds = load_dataset("imdb")
        texts_train = ds["train"]["text"]
        labels_train = ds["train"]["label"]
        texts_val = ds["test"]["text"][:2000]
        labels_val = ds["test"]["label"][:2000]
    elif name == "sst2":
        ds = load_dataset("glue", "sst2")
        texts_train = ds["train"]["sentence"]
        labels_train = ds["train"]["label"]
        texts_val = ds["validation"]["sentence"]
        labels_val = ds["validation"]["label"]
    elif name == "wikitext":
        ds = load_dataset("wikitext", "wikitext-103-raw-v1")
        # for LM, return special format
        train_enc = tokenizer(
            "\n\n".join(ds["train"]["text"][:10000]),
            return_tensors="pt",
            max_length=max_len,
            truncation=True,
            padding="max_length",
        )
        val_enc = tokenizer(
            "\n\n".join(ds["validation"]["text"][:1000]),
            return_tensors="pt",
            max_length=max_len,
            truncation=True,
            padding="max_length",
        )
        return LMDataset(train_enc), LMDataset(val_enc)
    else:
        raise ValueError(f"Unknown dataset: {name}. Use a local file path for custom data.")

    print(f"Train: {len(texts_train)} samples, Val: {len(texts_val)} samples")

    train_enc = tokenizer(texts_train, truncation=True, padding="max_length",
                          max_length=max_len, return_tensors="pt")
    val_enc = tokenizer(texts_val, truncation=True, padding="max_length",
                        max_length=max_len, return_tensors="pt")

    return (
        TextDataset(train_enc, torch.tensor(labels_train)),
        TextDataset(val_enc, torch.tensor(labels_val)),
    )


def load_local_dataset(path: str, tokenizer, max_len: int):
    """Load dataset from local CSV or JSON file."""
    import json

    if path.endswith(".csv"):
        import csv
        with open(path, "r") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
    elif path.endswith(".json"):
        with open(path, "r") as f:
            rows = json.load(f)
    else:
        raise ValueError(f"Unsupported file format: {path}")

    texts = [r["text"] for r in rows]
    labels = [int(r["label"]) for r in rows]

    # 80/20 split
    split = int(0.8 * len(texts))
    train_texts, val_texts = texts[:split], texts[split:]
    train_labels, val_labels = labels[:split], labels[split:]

    train_enc = tokenizer(train_texts, truncation=True, padding="max_length",
                          max_length=max_len, return_tensors="pt")
    val_enc = tokenizer(val_texts, truncation=True, padding="max_length",
                        max_length=max_len, return_tensors="pt")

    return (
        TextDataset(train_enc, torch.tensor(train_labels)),
        TextDataset(val_enc, torch.tensor(val_labels)),
    )
