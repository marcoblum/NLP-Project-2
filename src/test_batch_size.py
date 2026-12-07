import torch

from transformers import (
    AutoConfig,
    AutoTokenizer,
    AutoModelForMultipleChoice
)
from torch.optim import AdamW

from src.preprocessing import (
    load_tokenized_dataset,
    create_dataloaders
)


def main():

    # INIT: Configuration
    model_name = "google/bert_uncased_L-4_H-512_A-8"
    batch_size = 64
    device = torch.device("cuda")

    # INIT: Model
    config = AutoConfig.from_pretrained(model_name)
    model = AutoModelForMultipleChoice.from_config(config)
    model = model.to(device)
    model.train()

    # INIT: Dataset and DataLoader
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    dataset = load_tokenized_dataset(tokenizer, splits=("train",))

    loaders = create_dataloaders(
        dataset, tokenizer, batch_size
    )

    optimizer = AdamW(model.parameters(), lr=1e-4)

    # TEST: GPU Memory
    torch.cuda.reset_peak_memory_stats()

    for step, batch in enumerate(loaders["train"]):

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        optimizer.zero_grad()

        # TEST: Forward and Backward Pass
        outputs = model(**batch)
        outputs.loss.backward()
        optimizer.step()

        print(f"Batch {step + 1}: successful")

        if step == 9:
            break

    print(
        f"Peak allocated GPU memory: "
        f"{torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB"
    )

    print(
        f"Peak reserved GPU memory: "
        f"{torch.cuda.max_memory_reserved() / 1024**3:.2f} GiB"
    )

    print("Batch size test completed successfully.")


if __name__ == "__main__":
    main()