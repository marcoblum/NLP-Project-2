import torch

from datasets import load_dataset
from torch.utils.data import DataLoader
from functools import partial

# PREPROCESS: Input Format
def preprocess(sample, tokenizer):
    sequences = [
        f"{sample['observation_1']} {sample['hypothesis_1']} {sample['observation_2']}",
        f"{sample['observation_1']} {sample['hypothesis_2']} {sample['observation_2']}"
    ]

    # PREPROCESS: Tokenization
    encoded = tokenizer(
        sequences,
        padding=False,
        truncation=False
    )

    # PREPROCESS: Label Mapping
    encoded["labels"] = sample["label"] - 1

    return encoded


# PREPROCESS: Batch Collation
def collate_fn(examples, tokenizer):
    batch_size = len(examples)
    num_choices = 2

    sequences = [
        {key: example[key][i] for key in tokenizer.model_input_names}
        for example in examples
        for i in range(num_choices)
    ]

    # PREPROCESS: Dynamic Padding
    batch = tokenizer.pad(
        sequences,
        padding=True,
        return_tensors="pt"
    )

    # PREPROCESS: Tensor Reshaping
    batch = {
        key: value.reshape(batch_size, num_choices, -1)
        for key, value in batch.items()
    }

    batch["labels"] = torch.tensor(
        [example["labels"] for example in examples]
    )

    return batch


# PREPROCESS: Dataset Loading
def load_tokenized_dataset(tokenizer, splits=("train", "validation")):
    dataset = load_dataset("amarfurt/art-nlp-hs26")

    # PREPROCESS: Dataset Mapping
    tokenized_dataset = {
        split: dataset[split].map(
            preprocess,
            fn_kwargs={"tokenizer": tokenizer},
            remove_columns=dataset[split].column_names
        )
        for split in splits
    }

    return tokenized_dataset


# INIT: DataLoader
def create_dataloaders(tokenized_dataset, tokenizer, batch_size):
    collator = partial(collate_fn, tokenizer=tokenizer)

    return {
        split: DataLoader(
            data,
            batch_size=batch_size,
            shuffle=(split == "train"),
            collate_fn=collator
        )
        for split, data in tokenized_dataset.items()
    }