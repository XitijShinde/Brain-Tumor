
import argparse
from pathlib import Path

import torch
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from ml.data import prepare_data, get_loader, CLASSES
from ml.models import create_model


PROJECT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_DIR / "outputs" / "evaluation"


def find_checkpoint():

    # Search for model checkpoint files
    checkpoint_files = []

    for extension in ("*.pth", "*.pt"):
        checkpoint_files.extend(
            (PROJECT_DIR / "outputs").rglob(extension)
        )

    # Exclude smoke-test checkpoints
    checkpoint_files = [
        path for path in checkpoint_files
        if "smoke_test" not in str(path).lower()
        and "smoketest" not in str(path).lower()
    ]

    if not checkpoint_files:
        raise FileNotFoundError(
            "No trained model checkpoint found in outputs/. "
            "Please check where train.py saves the model."
        )

    # Prefer checkpoint files containing 'best' in their name
    best_files = [
        path for path in checkpoint_files
        if "best" in path.stem.lower()
    ]

    candidates = best_files if best_files else checkpoint_files

    # Select the most recently modified candidate
    checkpoint_path = max(
        candidates,
        key=lambda path: path.stat().st_mtime
    )

    return checkpoint_path


def load_trained_model(checkpoint_path, device):

    print("\nLoading checkpoint:", checkpoint_path)

    model = create_model(pretrained=False)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    # Support common checkpoint formats
    if isinstance(checkpoint, dict):

        state_dict = None

        for key in (
            "model_state_dict",
            "state_dict",
            "model"
        ):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                state_dict = checkpoint[key]
                break

        if state_dict is None:
            state_dict = checkpoint

    else:
        raise ValueError("Unsupported checkpoint format.")

    # Handle checkpoints saved using DataParallel
    if any(key.startswith("module.") for key in state_dict):
        state_dict = {
            key.replace("module.", "", 1): value
            for key, value in state_dict.items()
        }

    model.load_state_dict(state_dict)

    model = model.to(device)
    model.eval()

    print("Trained model loaded successfully!")

    return model


def evaluate_model(model, test_loader, device):

    y_true = []
    y_pred = []

    print("\nEvaluating test dataset...")

    with torch.inference_mode():

        for images, labels in test_loader:

            images = images.to(device)

            outputs = model(images)

            predictions = torch.argmax(outputs, dim=1)

            y_true.extend(labels.cpu().numpy().tolist())
            y_pred.extend(predictions.cpu().numpy().tolist())

    return y_true, y_pred


def save_confusion_matrix(y_true, y_pred):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(CLASSES)))
    )

    plt.figure(figsize=(9, 7))

    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title("Brain Tumor Classification - Confusion Matrix")
    plt.colorbar()

    positions = range(len(CLASSES))

    plt.xticks(positions, CLASSES, rotation=30, ha="right")
    plt.yticks(positions, CLASSES)

    # Display values inside each cell
    threshold = cm.max() / 2 if cm.max() > 0 else 0

    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):

            plt.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black"
            )

    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    plt.tight_layout()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    save_path = OUTPUT_DIR / "confusion_matrix.png"

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print("\nConfusion matrix saved at:", save_path)


def print_metrics(y_true, y_pred):

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred, average="macro", zero_division=0
    )

    recall = recall_score(
        y_true, y_pred, average="macro", zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, average="macro", zero_division=0
    )

    print("\n========== TEST RESULTS ==========")

    print(f"Accuracy  : {accuracy * 100:.2f}%")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1-score  : {f1:.4f}")

    print("\n========== CLASSIFICATION REPORT ==========")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(len(CLASSES))),
            target_names=CLASSES,
            zero_division=0
        )
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to the trained model checkpoint"
    )

    args = parser.parse_args()

    # Select GPU if available
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    # Find the trained model checkpoint
    if args.checkpoint:
        checkpoint_path = Path(args.checkpoint)

        if not checkpoint_path.is_absolute():
            checkpoint_path = PROJECT_DIR / checkpoint_path

        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )
    else:
        checkpoint_path = find_checkpoint()

    # Load trained model
    model = load_trained_model(checkpoint_path, device)

    # Load dataset
    print("\nPreparing dataset...")

    df, root = prepare_data()

    # Load only test images
    test_loader = get_loader(
        df,
        root,
        "test",
        smoke_test=False
    )

    print("Test images:", len(test_loader.dataset))

    # Evaluate model
    y_true, y_pred = evaluate_model(
        model,
        test_loader,
        device
    )

    # Display evaluation metrics
    print_metrics(y_true, y_pred)

    # Generate confusion matrix
    save_confusion_matrix(y_true, y_pred)

    print("\nEvaluation completed successfully!")


if __name__ == "__main__":
    main()
