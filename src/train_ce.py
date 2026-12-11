import argparse
import json
import os
import random
import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

from src.dataset import get_dataloaders
from src.models import build_model


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evaluate_classifier(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model.forward_logits(x)
            loss = criterion(logits, y)

            total_loss += loss.item() * x.size(0)
            preds = torch.argmax(logits, dim=1)
            all_preds.append(preds.cpu().numpy())
            all_targets.append(y.cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    return {
        "loss": total_loss / len(loader.dataset),
        "acc": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def main():
    parser = argparse.ArgumentParser(description="Train Cross-Entropy baseline on MixedWM38 ID classes.")
    parser.add_argument(
        "--backbone",
        type=str,
        default="resnet18",
        choices=["resnet18", "convnext_tiny", "vit_tiny"],
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=None, help="Override default backbone learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    # Backbone-appropriate default learning rates
    default_lrs = {"resnet18": 1e-3, "convnext_tiny": 5e-4, "vit_tiny": 5e-4}
    lr = args.lr if args.lr is not None else default_lrs[args.backbone]

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    loaders, meta = get_dataloaders(
        batch_size=args.batch_size,
        two_crop=False,
        num_workers=args.num_workers,
    )
    model = build_model(args.backbone, num_classes=meta["num_classes"]).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_path = os.path.join("checkpoints", f"{args.backbone}_ce.pt")
    hist_path = os.path.join("results", f"{args.backbone}_ce_history.json")

    best_val_f1 = -1.0
    history = []
    start_time = time.time()

    print(f"=== Training Cross-Entropy | Backbone: {args.backbone} | Device: {device} | LR: {lr} ===")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0

        for x, y in loaders["train"]:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model.forward_logits(x)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * x.size(0)

        scheduler.step()
        train_loss = running_loss / len(loaders["train"].dataset)
        val_metrics = evaluate_classifier(model, loaders["val"], criterion, device)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["acc"],
            "val_macro_f1": val_metrics["macro_f1"],
        }
        history.append(row)

        saved_tag = ""
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            torch.save(
                {
                    "backbone": args.backbone,
                    "method": "ce",
                    "epoch": epoch,
                    "val_macro_f1": best_val_f1,
                    "state_dict": model.state_dict(),
                },
                ckpt_path,
            )
            saved_tag = " [Saved Best]"

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Val Acc: {val_metrics['acc']*100:.2f}% | "
            f"Val Macro-F1: {val_metrics['macro_f1']*100:.2f}%{saved_tag}"
        )

    elapsed = time.time() - start_time
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump({"config": vars(args), "best_val_macro_f1": best_val_f1, "history": history}, f, indent=2)

    print(f"\nFinished in {elapsed/60:.2f} min | Best Val Macro-F1: {best_val_f1*100:.2f}% -> {ckpt_path}\n")


if __name__ == "__main__":
    main()