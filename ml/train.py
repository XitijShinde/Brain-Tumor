"""Training.

  python -m ml.train --model swin_t
  python -m ml.train --model resnet50
  python -m ml.train --model swin_t --resume          # continue after a crash
  python -m ml.train --model swin_t --smoke-test      # tiny fast run

Stage 1: only the final layer is trained (3 epochs, lr 1e-3).
Stage 2: everything is trained (up to 20 epochs), 2 warmup epochs then cosine.
The test set is NOT used here.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from tqdm import tqdm

from ml.data import PROJECT_ROOT, SEED, get_dataloaders
from ml.models import HPARAMS, build_model, get_head

HEAD_LR_STAGE1 = 1e-3
WARMUP_EPOCHS = 2
PATIENCE = 5
CLIP = 1.0


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_optimizer(model, name, stage):
    """AdamW. Stage 1 trains the head only; stage 2 uses a lower lr for the backbone."""
    hp = HPARAMS[name]
    head = get_head(model, name)
    head_ids = {id(p) for p in head.parameters()}
    if stage == 1:
        for p in model.parameters():          # freeze everything...
            p.requires_grad = False
        for p in head.parameters():           # ...except the head
            p.requires_grad = True
        groups = [{"params": list(head.parameters()), "lr": HEAD_LR_STAGE1}]
    else:
        for p in model.parameters():          # unfreeze everything
            p.requires_grad = True
        backbone = [p for p in model.parameters() if id(p) not in head_ids]
        groups = [{"params": backbone, "lr": hp["backbone_lr"]},
                  {"params": list(head.parameters()), "lr": hp["head_lr"]}]
    return torch.optim.AdamW(groups, weight_decay=hp["weight_decay"])


def make_scheduler(optimizer, stage, steps_per_epoch, epochs):
    """Stage 1: constant lr. Stage 2: linear warmup, then cosine down to 0.
    Called once per batch."""
    if stage == 1:
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: 1.0)
    warmup = WARMUP_EPOCHS * steps_per_epoch
    total = epochs * steps_per_epoch

    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def train_one_epoch(model, loader, optimizer, scheduler, scaler, device, loss_fn):
    model.train()
    total, n = 0.0, 0
    for x, y in tqdm(loader, leave=False, desc="train"):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=scaler.is_enabled()):  # mixed precision
            loss = loss_fn(model(x), y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)                                   # so clipping sees real gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        total += loss.item() * len(y)
        n += len(y)
    return total / n


@torch.no_grad()
def validate(model, loader, device, loss_fn, use_amp):
    model.eval()
    total, n, preds, labels = 0.0, 0, [], []
    for x, y in tqdm(loader, leave=False, desc="val"):
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            out = model(x)
        total += loss_fn(out.float(), y).item() * len(y)
        n += len(y)
        preds += out.argmax(1).cpu().tolist()
        labels += y.cpu().tolist()
    acc = float(np.mean(np.array(preds) == np.array(labels)))
    return total / n, acc, f1_score(labels, preds, average="macro")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(HPARAMS))
    ap.add_argument("--output-dir", default=None, help="default: outputs/<model>")
    ap.add_argument("--resume", action="store_true", help="continue from last.pt in the output dir")
    ap.add_argument("--smoke-test", action="store_true", help="tiny quick run to check everything works")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--head-epochs", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=20, help="max epochs after unfreezing")
    args = ap.parse_args()

    if args.smoke_test:
        args.head_epochs, args.epochs = 1, 2
    out_dir = Path(args.output_dir) if args.output_dir else \
        PROJECT_ROOT / "outputs" / (("smoke_" if args.smoke_test else "") + args.model)
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(SEED)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    if not use_cuda:
        print("WARNING: no GPU found. Training on the CPU will be very slow (hours per epoch for swin_t).")
    print(f"Device: {device} | model: {args.model} | output: {out_dir}")

    loaders = get_dataloaders(args.batch_size, smoke_test=args.smoke_test)
    steps = len(loaders["train"])
    model = build_model(args.model).to(device)
    loss_fn = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler(enabled=use_cuda)
    total_epochs = args.head_epochs + args.epochs

    # Training state (restored from last.pt when resuming)
    epoch, best_f1, bad_epochs, history = 0, -1.0, 0, []
    ckpt = None
    if args.resume:
        last = out_dir / "last.pt"
        if not last.exists():
            raise SystemExit(f"--resume given but {last} does not exist")
        ckpt = torch.load(last, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        epoch, best_f1, bad_epochs, history = ckpt["epoch"], ckpt["best_f1"], ckpt["bad_epochs"], ckpt["history"]
        print(f"Resumed after epoch {epoch}/{total_epochs} (best val macro-F1 so far {best_f1:.4f})")
        if ckpt["finished"]:
            print("Training had already finished. Nothing to do.")
            return

    stage = None
    optimizer = scheduler = None
    while epoch < total_epochs:
        new_stage = 1 if epoch < args.head_epochs else 2
        if new_stage != stage:  # first epoch, or the moment we unfreeze
            stage = new_stage
            optimizer = make_optimizer(model, args.model, stage)
            scheduler = make_scheduler(optimizer, stage, steps, args.head_epochs if stage == 1 else args.epochs)
            if ckpt is not None:  # restore optimizer/scheduler only if resuming into the same stage
                if ckpt["stage"] == stage:
                    optimizer.load_state_dict(ckpt["optimizer_state"])
                    scheduler.load_state_dict(ckpt["scheduler_state"])
                ckpt = None
            if stage == 2:
                if epoch == args.head_epochs:
                    bad_epochs = 0  # patience counts from the moment we unfreeze
                print("\n--- Stage 2: all layers unfrozen ---")
            else:
                print("--- Stage 1: training the final layer only ---")

        t0 = time.time()
        train_loss = train_one_epoch(model, loaders["train"], optimizer, scheduler, scaler, device, loss_fn)
        val_loss, val_acc, val_f1 = validate(model, loaders["val"], device, loss_fn, use_cuda)
        epoch += 1

        improved = val_f1 > best_f1
        if improved:
            best_f1, bad_epochs = val_f1, 0
            torch.save({"model_name": args.model, "model_state": model.state_dict(),
                        "epoch": epoch, "val_macro_f1": val_f1}, out_dir / "best.pt")
        elif stage == 2:
            bad_epochs += 1

        history.append({"epoch": epoch, "stage": stage, "train_loss": train_loss, "val_loss": val_loss,
                        "val_acc": val_acc, "val_macro_f1": val_f1, "lr": optimizer.param_groups[-1]["lr"]})
        print(f"Epoch {epoch:2d}/{total_epochs} stage {stage} | train loss {train_loss:.4f} | val loss {val_loss:.4f} "
              f"| val acc {val_acc:.4f} | val macro-F1 {val_f1:.4f}{' *best*' if improved else ''} | {time.time()-t0:.0f}s")

        stop = stage == 2 and bad_epochs >= PATIENCE
        # Checkpoint after every epoch, so a crash loses at most one epoch
        torch.save({"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(), "epoch": epoch, "stage": stage,
                    "best_f1": best_f1, "bad_epochs": bad_epochs, "history": history,
                    "finished": stop or epoch >= total_epochs}, out_dir / "last.pt")
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
        if stop:
            print(f"Early stopping: no improvement in val macro-F1 for {PATIENCE} epochs.")
            break

    print(f"\nDone. Best val macro-F1: {best_f1:.4f}. Best model saved to {out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
