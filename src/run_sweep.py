import torch
import wandb
import gc
import argparse

from pathlib import Path
from transformers import (
    AutoConfig,
    AutoTokenizer,
    AutoModelForMultipleChoice,
    set_seed
)
from torch.optim import AdamW

from src.preprocessing import (
    load_tokenized_dataset,
    create_dataloaders
)
from src.training import fit, create_scheduler


# INIT: Project Configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "google/bert_uncased_L-4_H-512_A-8"
PROJECT_NAME = "NLP-Project-2"


# TRAIN: Sweep Experiment
def run_experiment():

    with wandb.init(project=PROJECT_NAME) as run:

        hp = run.config

        # INIT: Random Seed
        set_seed(hp.seed)

        # INIT: Device
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # INIT: Model Configuration
        config = AutoConfig.from_pretrained(MODEL_NAME)
        config.hidden_dropout_prob = hp.hidden_dropout
        config.attention_probs_dropout_prob = hp.attention_dropout

        # INIT: Model Weights
        if hp.initialization == "random":
            model = AutoModelForMultipleChoice.from_config(config)

        elif hp.initialization == "pretrained":
            model = AutoModelForMultipleChoice.from_pretrained(
                MODEL_NAME,
                config=config
            )

        else:
            raise ValueError("Unknown initialization")

        model = model.to(device)

        # INIT: Tokenizer and Dataset
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        tokenized_dataset = load_tokenized_dataset(tokenizer)

        # INIT: DataLoader
        loaders = create_dataloaders(
            tokenized_dataset,
            tokenizer,
            hp.batch_size
        )

        # INIT: Optimizer
        optimizer = AdamW(
            model.parameters(),
            lr=hp.learning_rate,
            weight_decay=hp.weight_decay
        )

        # INIT: Learning Rate Scheduler
        scheduler = create_scheduler(
            optimizer,
            loaders["train"],
            hp.epochs,
            scheduler_type=hp.scheduler,
            warmup_ratio=hp.warmup_ratio
        )

        # INIT: Run Name
        run.name = (
            f"bert-{hp.initialization}"
            f"-lr{hp.learning_rate}"
            f"-bs{hp.batch_size}"
            f"-do{hp.hidden_dropout}"
            f"-ado{hp.attention_dropout}"
            f"-wd{hp.weight_decay}"
            f"-{hp.scheduler}"
            f"-wu{hp.warmup_ratio}"
            f"-seed{hp.seed}"
        )

        # INIT: Checkpoint Path
        checkpoint_path = (
            PROJECT_ROOT / "checkpoints" / run.id / "best.pt"
        )

        # TRAIN: Model Training
        best_accuracy = fit(
            model,
            loaders["train"],
            loaders["validation"],
            optimizer,
            device,
            hp.epochs,
            hp.patience,
            checkpoint_path,
            run=run,
            scheduler=scheduler
        )

        # TRAIN: Run Summary
        run.summary["best_val_accuracy"] = best_accuracy
        run.summary["checkpoint_path"] = str(checkpoint_path)
        run.log({"best_val_accuracy": best_accuracy})

        # CLEANUP: GPU Memory
        del scheduler
        del optimizer
        del model

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# INIT: Sweep Configuration
def create_sweep_config(initialization):

    if initialization == "random":
        learning_rates = [5e-5, 1e-4, 3e-4]

    elif initialization == "pretrained":
        learning_rates = [5e-6, 1e-5, 2e-5, 5e-5, 1e-4]

    else:
        raise ValueError("Unknown initialization")

    return {
        "name": f"bert-{initialization}-sweep",
        "method": "bayes",

        # INIT: Optimization Metric
        "metric": {
            "name": "best_val_accuracy",
            "goal": "maximize"
        },

        # INIT: Hyperparameter Search Space
        "parameters": {
            "initialization": {
                "value": initialization
            },
            "learning_rate": {
                "values": learning_rates
            },
            "batch_size": {
                "values": [16, 32, 64]
            },
            "hidden_dropout": {
                "values": [0.05, 0.1, 0.2, 0.3]
            },
            "attention_dropout": {
                "values": [0.05, 0.1, 0.2]
            },
            "weight_decay": {
                "values": [0.0, 0.01, 0.1]
            },
            "scheduler": {
                "values": ["constant", "linear", "cosine"]
            },
            "warmup_ratio": {
                "values": [0.0, 0.05, 0.1]
            },
            "epochs": {
                "value": 20
            },
            "patience": {
                "value": 3
            },
            "seed": {
                "value": 42
            }
        }
    }


# INIT: Sweep Agent
def main():

    # INIT: Command Line Arguments
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--initialization",
        choices=["random", "pretrained"],
        required=True
    )

    parser.add_argument(
        "--count",
        type=int,
        default=20
    )

    parser.add_argument(
        "--sweep-id",
        type=str,
        default=None
    )

    args = parser.parse_args()

    # INIT: Sweep Creation
    if args.sweep_id is None:
        sweep_config = create_sweep_config(args.initialization)

        sweep_id = wandb.sweep(
            sweep=sweep_config,
            project=PROJECT_NAME
        )

    else:
        sweep_id = args.sweep_id

    # TRAIN: Sweep Agent
    wandb.agent(
        sweep_id,
        function=run_experiment,
        count=args.count,
        project=PROJECT_NAME
    )


# TRAIN: Script Entry Point
if __name__ == "__main__":
    main()