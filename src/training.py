import torch
from pathlib import Path
from transformers import get_scheduler


# TRAIN: Training Epoch
def train_one_epoch(model, train_loader, optimizer, device,
                    scheduler=None):
    model.train()

    total_loss = 0
    total_correct = 0
    total_samples = 0

    for batch in train_loader:
        batch = {key: value.to(device) for key, value in batch.items()}

        optimizer.zero_grad()

        # TRAIN: Forward Pass
        outputs = model(**batch)
        loss = outputs.loss

        # TRAIN: Backpropagation
        loss.backward()

        # TRAIN: Weight Update
        optimizer.step()

        # TRAIN: Learning Rate Scheduling
        if scheduler is not None:
            scheduler.step()

        # TRAIN: Metrics
        predictions = outputs.logits.argmax(dim=1)
        batch_size = batch["labels"].size(0)

        total_loss += loss.item() * batch_size
        total_correct += (predictions == batch["labels"]).sum().item()
        total_samples += batch_size

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples
    }


# EVAL: Validation Epoch
def evaluate(model, val_loader, device):
    model.eval()

    total_loss = 0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for batch in val_loader:
            batch = {key: value.to(device) for key, value in batch.items()}

            # EVAL: Forward Pass
            outputs = model(**batch)

            # EVAL: Metrics
            predictions = outputs.logits.argmax(dim=1)
            batch_size = batch["labels"].size(0)

            total_loss += outputs.loss.item() * batch_size
            total_correct += (predictions == batch["labels"]).sum().item()
            total_samples += batch_size

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples
    }


# TRAIN: Training Loop
def fit(model, train_loader, val_loader, optimizer,
        device, epochs, patience, checkpoint_path,
        run=None, scheduler=None):

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    best_accuracy = -1.0
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, device,
            scheduler=scheduler
        )

        val_metrics = evaluate(model, val_loader, device)

        # TRAIN: Current Learning Rate
        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch}/{epochs} | "
            f"Train Loss: {train_metrics['loss']:.4f} | "
            f"Train Acc: {train_metrics['accuracy']:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Val Acc: {val_metrics['accuracy']:.4f} | "
            f"LR: {current_lr:.2e}"
        )

        # TRAIN: W&B Logging
        if run is not None:
            run.log({
                "epoch": epoch,
                "train/loss": train_metrics["loss"],
                "train/accuracy": train_metrics["accuracy"],
                "val/loss": val_metrics["loss"],
                "val/accuracy": val_metrics["accuracy"],
                "train/learning_rate": current_lr
            })

        # TRAIN: Model Checkpointing
        if val_metrics["accuracy"] > best_accuracy:
            best_accuracy = val_metrics["accuracy"]
            epochs_without_improvement = 0
            torch.save(model.state_dict(), checkpoint_path)

        else:
            epochs_without_improvement += 1

        # TRAIN: Early Stopping
        if epochs_without_improvement >= patience:
            print(f"Early stopping at epoch {epoch}")
            break

    return best_accuracy

# INIT: Learning Rate Scheduler
def create_scheduler(optimizer, train_loader, epochs,
                     scheduler_type="constant", warmup_ratio=0.0):

    # INIT: Training Steps
    total_steps = len(train_loader) * epochs

    # INIT: Warmup Steps
    warmup_steps = int(total_steps * warmup_ratio)

    if scheduler_type == "constant" and warmup_steps > 0:
        scheduler_type = "constant_with_warmup"

    scheduler = get_scheduler(
        name=scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )

    return scheduler