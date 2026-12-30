"""Evaluate a trained model on the TEST set (use once per model).

  python -m ml.evaluate --model swin_t

Writes into outputs/<model>/ : metrics.json, predictions_<model>.csv,
confusion_matrix.png, training_curves.png, gradcam_examples.png.
If outputs/swin_t and outputs/resnet50 both have predictions, it also writes
outputs/comparison.csv.
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)
from tqdm import tqdm

from ml.data import CLASSES, IMG_SIZE, PROJECT_ROOT, get_data_root, get_dataloaders, get_split, get_transforms
from ml.gradcam import GradCAM, overlay
from ml.models import HPARAMS, count_params, load_trained


# --------------------------------------------------------------------------
# Metrics from a predictions table (works for any model, e.g. a teammate's)
# --------------------------------------------------------------------------
def compute_metrics(pred_df: pd.DataFrame) -> dict:
    y = pred_df["true_label"].map(CLASSES.index).to_numpy()
    p = pred_df["predicted_label"].map(CLASSES.index).to_numpy()
    probs = pred_df[[f"prob_{c}" for c in CLASSES]].to_numpy()
    prec, rec, f1, support = precision_recall_fscore_support(y, p, labels=range(4), zero_division=0)
    auc_each = [roc_auc_score((y == i).astype(int), probs[:, i]) for i in range(4)]
    return {
        "n_test_images": int(len(y)),
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro")),
        "roc_auc_macro_ovr": float(roc_auc_score(y, probs, multi_class="ovr", average="macro")),
        "per_class": {c: {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i]),
                          "roc_auc": float(auc_each[i]), "support": int(support[i])}
                      for i, c in enumerate(CLASSES)},
        "confusion_matrix": confusion_matrix(y, p, labels=range(4)).tolist(),
    }


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------
def plot_confusion(cm, path, title):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(4), CLASSES, rotation=30)
    ax.set_yticks(range(4), CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_curves(history, path, title):
    h = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, cols, name in zip(axes, [["train_loss", "val_loss"], ["val_acc"], ["val_macro_f1"]],
                              ["Loss", "Validation accuracy", "Validation macro-F1"]):
        for c in cols:
            ax.plot(h["epoch"], h[c], marker="o", ms=3, label=c)
        stage2_start = h[h["stage"] == 2]["epoch"].min()
        if not np.isnan(stage2_start):
            ax.axvline(stage2_start - 0.5, color="gray", ls="--", label="unfreeze")
        ax.set_title(name)
        ax.set_xlabel("epoch")
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# Model size and speed
# --------------------------------------------------------------------------
@torch.no_grad()
def measure_speed(model, device, runs=50):
    """Average time to classify one 224x224 image (batch of 1), in milliseconds."""
    x = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, device=device)
    for _ in range(10):   # warm-up
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(runs):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.time() - t0) / runs * 1000


# --------------------------------------------------------------------------
# Grad-CAM examples from the test set
# --------------------------------------------------------------------------
def gradcam_examples(model, name, pred_df, root, path, n_each=4):
    """Heatmaps for some correctly and some wrongly classified test images."""
    pred_df = pred_df.reset_index(drop=True)
    wrong = pred_df[pred_df["true_label"] != pred_df["predicted_label"]].head(n_each)
    right = pred_df[pred_df["true_label"] == pred_df["predicted_label"]].sample(n_each, random_state=42)
    chosen = [("correct", r) for _, r in right.iterrows()] + [("WRONG", r) for _, r in wrong.iterrows()]

    device = next(model.parameters()).device
    cam_tool, tf = GradCAM(model, name), get_transforms(train=False)
    fig, axes = plt.subplots(2, len(chosen), figsize=(2.6 * len(chosen), 5.6), squeeze=False)
    for k, (kind, row) in enumerate(chosen):
        img = Image.open(root / row["relative_path"]).convert("RGB")
        cam, idx, probs = cam_tool(tf(img).unsqueeze(0).to(device))
        axes[0, k].imshow(img.resize((IMG_SIZE, IMG_SIZE)))
        axes[1, k].imshow(overlay(img, cam))
        axes[0, k].set_title(f"{kind}\ntrue: {row['true_label']}\npred: {CLASSES[idx]} ({probs[idx]:.0%})",
                             fontsize=8, color="green" if kind == "correct" else "red")
        axes[0, k].axis("off"); axes[1, k].axis("off")
    fig.suptitle(f"Grad-CAM on test images ({name}): top = image, bottom = heatmap")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return len(wrong)


# --------------------------------------------------------------------------
# Comparison table (needs predictions from both models)
# --------------------------------------------------------------------------
def make_comparison(out_root: Path):
    rows = []
    for name in HPARAMS:
        pred_file = out_root / name / f"predictions_{name}.csv"
        if not pred_file.exists():
            continue
        m = compute_metrics(pd.read_csv(pred_file))
        info_file = out_root / name / "metrics.json"
        info = json.loads(info_file.read_text()) if info_file.exists() else {}
        rows.append({"model": name, "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                     **{f"recall_{c}": m["per_class"][c]["recall"] for c in CLASSES},
                     "params_millions": info.get("params_millions", "n/a"),
                     "file_size_mb": info.get("file_size_mb", "n/a"),
                     "ms_per_image": info.get("ms_per_image", "n/a")})
    if len(rows) < 2:
        print("Comparison table needs predictions from both swin_t and resnet50. Skipped.")
        return
    table = pd.DataFrame(rows)
    table.to_csv(out_root / "comparison.csv", index=False)
    print("\nComparison:\n", table.round(4).to_string(index=False))


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(HPARAMS))
    ap.add_argument("--output-dir", default=None, help="default: outputs/<model>")
    ap.add_argument("--force", action="store_true", help="evaluate again even though results exist")
    args = ap.parse_args()

    out_dir = Path(args.output_dir) if args.output_dir else PROJECT_ROOT / "outputs" / args.model
    weights = out_dir / "best.pt"
    metrics_file = out_dir / "metrics.json"
    if not weights.exists():
        raise SystemExit(f"{weights} not found. Train the model first.")
    # The test set should be looked at once. Refuse to repeat unless forced.
    if metrics_file.exists() and not args.force:
        raise SystemExit(f"{metrics_file} already exists: this model was already tested. "
                         "Use --force only if you really need to rerun.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_trained(args.model, weights, device)
    loader = get_dataloaders(32)["test"]
    root = get_data_root()
    test_rows = get_split(root).query("split == 'test'").reset_index(drop=True)  # same order as the loader

    # ---- run the model on the test set ----
    all_probs = []
    with torch.no_grad():
        for x, _ in tqdm(loader, desc="test"):
            all_probs.append(model(x.to(device)).softmax(1).cpu().numpy())
    probs = np.concatenate(all_probs)

    pred_df = pd.DataFrame({"relative_path": test_rows["relative_path"], "true_label": test_rows["label"],
                            "predicted_label": [CLASSES[i] for i in probs.argmax(1)]})
    for i, c in enumerate(CLASSES):
        pred_df[f"prob_{c}"] = probs[:, i]
    pred_df.to_csv(out_dir / f"predictions_{args.model}.csv", index=False)

    # ---- metrics, size, speed ----
    m = compute_metrics(pred_df)
    m.update({"model": args.model, "best_epoch": torch.load(weights, map_location="cpu")["epoch"],
              "params_millions": round(count_params(model) / 1e6, 2),
              "file_size_mb": round(weights.stat().st_size / 1e6, 1),
              "ms_per_image": round(measure_speed(model, device), 2), "speed_device": str(device)})
    metrics_file.write_text(json.dumps(m, indent=2))

    # ---- plots ----
    plot_confusion(m["confusion_matrix"], out_dir / "confusion_matrix.png", f"{args.model} - test set")
    history_file = out_dir / "history.json"
    if history_file.exists():
        plot_curves(json.loads(history_file.read_text()), out_dir / "training_curves.png", args.model)
    n_wrong = gradcam_examples(model, args.model, pred_df, root, out_dir / "gradcam_examples.png")

    # ---- print summary ----
    print(f"\n=== {args.model} on the test set ({m['n_test_images']} images) ===")
    print(f"accuracy {m['accuracy']:.4f} | macro-F1 {m['macro_f1']:.4f} | ROC-AUC (macro, one-vs-rest) {m['roc_auc_macro_ovr']:.4f}")
    print(pd.DataFrame(m["per_class"]).T.round(4).to_string())
    print("\nConfusion matrix (rows = true, columns = predicted):")
    print(pd.DataFrame(m["confusion_matrix"], index=CLASSES, columns=CLASSES).to_string())
    print(f"\nWrong predictions: {int((pred_df.true_label != pred_df.predicted_label).sum())} "
          f"(Grad-CAM shown for {n_wrong})")
    print(f"size {m['params_millions']} M params, {m['file_size_mb']} MB | {m['ms_per_image']} ms/image on {device}")
    print(f"Files saved in {out_dir}")
    make_comparison(out_dir.parent)


if __name__ == "__main__":
    main()
