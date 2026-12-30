
"""
Train ResNet-50 for brain tumor MRI classification.

Commands:
    python -m ml.train --model resnet50
    python -m ml.train --model resnet50 --smoke-test
    python -m ml.train --model resnet50 --resume
    python -m ml.train --model resnet50 --output-dir outputs/experiment1
"""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.nn.utils import clip_grad_norm_

from ml.data import prepare_data, get_loader, set_seed
from ml.models import create_model


def get_device():
    """Use GPU if available, otherwise CPU."""
    if torch.cuda.is_available():
        print("Using GPU:", torch.cuda.get_device_name(0))
        return torch.device("cuda")

    print("WARNING: GPU not available. Training on CPU will be slow.")
    return torch.device("cpu")


def run_epoch(model, loader, criterion, device,
              optimizer=None, scaler=None, head_only=False,
              smoke_test=False):
    """Train or validate for one epoch."""

    training = optimizer is not None

    if training:
        model.train()

        # Keep frozen backbone BatchNorm statistics unchanged
        if head_only:
            model.eval()
            model.fc.train()
    else:
        model.eval()

    total_loss = 0.0
    all_labels = []
    all_predictions = []

    for batch_index, (images, labels) in enumerate(loader):

        if smoke_test and batch_index >= 1:
            break

        images = images.to(device)
        labels = labels.to(device)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):

            with torch.amp.autocast(
                device_type=device.type,
                enabled=(device.type == "cuda")
            ):
                outputs = model(images)
                loss = criterion(outputs, labels)

            if training:
                scaler.scale(loss).backward()

                scaler.unscale_(optimizer)
                clip_grad_norm_(model.parameters(), max_norm=1.0)

                scaler.step(optimizer)
                scaler.update()

        total_loss += loss.item() * labels.size(0)

        predictions = outputs.argmax(dim=1)

        all_labels.extend(labels.cpu().tolist())
        all_predictions.extend(predictions.cpu().tolist())

    if not all_labels:
        raise RuntimeError("No images were loaded.")

    avg_loss = total_loss / len(all_labels)

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return avg_loss, macro_f1


def save_checkpoint(path, model, optimizer, scheduler,
                    scaler, stage, epoch, best_f1,
                    bad_epochs, history):

    """Save complete training state for resuming."""

    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "stage": stage,
        "epoch": epoch,
        "best_f1": best_f1,
        "bad_epochs": bad_epochs,
        "history": history,
    }

    temp_path = Path(str(path) + ".tmp")

    torch.save(checkpoint, temp_path)
    temp_path.replace(path)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model", default="resnet50",
        choices=["resnet50"]
    )

    parser.add_argument(
        "--output-dir", default="outputs/resnet50"
    )

    parser.add_argument(
        "--resume", action="store_true"
    )

    parser.add_argument(
        "--smoke-test", action="store_true"
    )

    args = parser.parse_args()

    set_seed(42)

    device = get_device()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = output_dir / "last_checkpoint.pt"
    best_path = output_dir / "best_model.pt"

    # Load and validate dataset
    df, root = prepare_data()

    train_loader = get_loader(
        df, root, "train",
        batch_size=8 if args.smoke_test else 32,
        smoke_test=args.smoke_test
    )

    val_loader = get_loader(
        df, root, "val",
        batch_size=8 if args.smoke_test else 32,
        smoke_test=args.smoke_test
    )

    print("Training images:", len(train_loader.dataset))
    print("Validation images:", len(val_loader.dataset))

    # Create ResNet-50
    model = create_model(pretrained=True)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(device.type == "cuda")
    )

    best_f1 = -1.0
    history = []
    checkpoint = None

    # Resume previous training if requested
    if args.resume:

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                "No checkpoint found. Start training without --resume."
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False
        )

        model.load_state_dict(checkpoint["model"])

        best_f1 = checkpoint["best_f1"]
        history = checkpoint["history"]

        print("Resuming training...")
        print("Previous stage:", checkpoint["stage"])
        print("Previous epoch:", checkpoint["epoch"])

    elif checkpoint_path.exists():

        print("Existing checkpoint found.")
        print("Use --resume to continue or choose another output directory.")

        return

    # Stage settings
    stages = [
        {
            "stage": 1,
            "epochs": 3,
            "head_only": True,
        },
        {
            "stage": 2,
            "epochs": 1 if args.smoke_test else 20,
            "head_only": False,
        }
    ]

    patience = 5
    training_finished = False

    for config in stages:

        stage = config["stage"]
        epochs = config["epochs"]
        head_only = config["head_only"]

        if args.smoke_test and stage == 2:
            # Smoke test checks that full-model fine-tuning works.
            pass

        # Skip completed stages during resume
        if checkpoint is not None and checkpoint["stage"] > stage:
            continue

        # Freeze or unfreeze model layers
        for name, parameter in model.named_parameters():
            parameter.requires_grad = (
                name.startswith("fc.")
                if head_only else True
            )

        # Separate learning rates for backbone and final layer
        if head_only:
            param_groups = [
                {"params": model.fc.parameters(), "lr": 1e-3}
            ]
        else:
            param_groups = [
                {
                    "params": [
                        p for n, p in model.named_parameters()
                        if not n.startswith("fc.")
                    ],
                    "lr": 1e-4
                },
                {
                    "params": model.fc.parameters(),
                    "lr": 1e-3
                }
            ]

        optimizer = torch.optim.AdamW(
            param_groups,
            weight_decay=1e-4
        )

        # Stage 1: cosine schedule.
        # Stage 2: two warmup epochs followed by cosine decay.
        if head_only:
            def lr_lambda(epoch):
                return 0.5 * (
                    1 + np.cos(np.pi * epoch / epochs)
                )
        else:
            def lr_lambda(epoch):
                warmup = 2
                if epoch < warmup:
                    return (epoch + 1) / warmup

                progress = (epoch - warmup) / max(1, epochs - warmup)

                return 0.5 * (1 + np.cos(np.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda
        )

        start_epoch = 0
        bad_epochs = 0

        # Restore optimizer and scheduler when resuming this stage
        if checkpoint is not None and checkpoint["stage"] == stage:

            start_epoch = checkpoint["epoch"]

            if start_epoch < epochs:
                optimizer.load_state_dict(checkpoint["optimizer"])
                scheduler.load_state_dict(checkpoint["scheduler"])
                scaler.load_state_dict(checkpoint["scaler"])

            bad_epochs = checkpoint["bad_epochs"]

        print(f"\nStarting Stage {stage}")
        print("Head only:", head_only)

        if args.smoke_test:
            stage_patience = 999
        else:
            stage_patience = patience

        for epoch in range(start_epoch, epochs):

            if stage == 2 and bad_epochs >= stage_patience:
                print("Early stopping triggered.")
                break

            train_loss, train_f1 = run_epoch(
                model, train_loader, criterion, device,
                optimizer, scaler, head_only,
                args.smoke_test
            )

            val_loss, val_f1 = run_epoch(
                model, val_loader, criterion, device,
                smoke_test=args.smoke_test
            )

            scheduler.step()

            history.append({
                "stage": stage,
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_f1": train_f1,
                "val_f1": val_f1,
            })

            print(
                f"Stage {stage} | Epoch {epoch + 1}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Train F1: {train_f1:.4f} | "
                f"Val F1: {val_f1:.4f}"
            )

            # Save best model based on validation macro-F1
            if val_f1 > best_f1:

                best_f1 = val_f1
                bad_epochs = 0

                torch.save(
                    model.state_dict(),
                    best_path
                )

                print("Best model saved.")

            else:
                bad_epochs += 1

            # Save checkpoint after every epoch
            save_checkpoint(
                checkpoint_path,
                model,
                optimizer,
                scheduler,
                scaler,
                stage,
                epoch + 1,
                best_f1,
                bad_epochs,
                history
            )

            if args.smoke_test:
                break

        # Smoke test deliberately stops after one epoch per stage
                # Smoke test runs one epoch in each stage.
        # The break inside the epoch loop already limits it to one.

    # Save history for later evaluation
    import pandas as pd

    pd.DataFrame(history).to_csv(
        output_dir / "training_history.csv",
        index=False
    )

    if not args.smoke_test:
        # Mark training complete
        (output_dir / "training_done.txt").write_text(
            f"Best validation macro-F1: {best_f1:.6f}"
        )

        print("\nTraining completed.")

    else:
        print("\nSmoke test completed.")
        print("This was only a code check, not final training.")

    print("Best validation macro-F1:", best_f1)
    print("Output directory:", output_dir)


if __name__ == "__main__":
    main()
