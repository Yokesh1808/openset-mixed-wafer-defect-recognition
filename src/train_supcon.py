import argparse
import json
import os
import random
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score

from src.dataset import WaferDataset, get_dataloaders, prepare_or_load_splits
from src.losses import SupConLoss
from src.models import build_model


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evaluate_classifier(
    model: nn.Module,
    loader: DataLoader,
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
    parser = argparse.ArgumentParser(description="Two-stage SupCon training on MixedWM38 ID classes.")
    parser.add_argument(
        "--backbone",
        type=str,
        default="resnet18",
        choices=["resnet18", "convnext_tiny", "vit_tiny"],
    )
    parser.add_argument("--sc_epochs", type=int, default=40, help="Stage 1 contrastive epochs")
    parser.add_argument("--cls_epochs", type=int, default=20, help="Stage 2 linear classifier epochs")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=None, help="Override Stage 1 learning rate")
    parser.add_argument("--cls_lr", type=float, default=5e-3, help="Stage 2 linear classifier learning rate")
    parser.add_argument("--temperature", type=float, default=0.07, help="SupCon temperature tau")
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    default_lrs = {"resnet18": 1e-3, "convnext_tiny": 5e-4, "vit_tiny": 5e-4}
    sc_lr = args.lr if args.lr is not None else default_lrs[args.backbone]

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    # Two-view loader for Stage 1 SupCon
    sc_loaders, meta = get_dataloaders(
        batch_size=args.batch_size,
        two_crop=True,
        num_workers=args.num_workers,
    )
    # Dedicated two-view validation loader to track out-of-sample SupCon loss
    split_data = prepare_or_load_splits()
    val_sc_ds = WaferDataset(
        split_data["X"], split_data["targets"], split_data["val_idx"], augment=True, two_crop=True
    )
    val_sc_loader = DataLoader(
        val_sc_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=use_amp,
        drop_last=False,
    )

    model = build_model(args.backbone, num_classes=meta["num_classes"], proj_dim=128).to(device)
    supcon_criterion = SupConLoss(temperature=args.temperature)

    # Train only encoder + projector in Stage 1
    sc_params = list(model.encoder.parameters()) + list(model.projector.parameters())
    optimizer_sc = torch.optim.AdamW(sc_params, lr=sc_lr, weight_decay=args.weight_decay)
    scheduler_sc = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer_sc, T_max=args.sc_epochs, eta_min=1e-6
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_path = os.path.join("checkpoints", f"{args.backbone}_supcon.pt")
    hist_path = os.path.join("results", f"{args.backbone}_supcon_history.json")

    best_sc_val_loss = float("inf")
    best_encoder_state = None
    sc_history = []
    start_time = time.time()

    print(f"=== Stage 1: SupCon Representation Learning | Backbone: {args.backbone} | tau={args.temperature} ===")
    for epoch in range(1, args.sc_epochs + 1):
        model.train()
        train_loss_sum, train_samples = 0.0, 0

        for (v1, v2), y in sc_loaders["train"]:
            bsz = y.size(0)
            v1 = v1.to(device, non_blocking=True)
            v2 = v2.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            images = torch.cat([v1, v2], dim=0)
            optimizer_sc.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                proj = model.forward_proj(images)  # (2*B, proj_dim)
                f1, f2 = torch.split(proj, [bsz, bsz], dim=0)
                features = torch.stack([f1, f2], dim=1)  # (B, 2, proj_dim)
                loss = supcon_criterion(features, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer_sc)
            scaler.update()

            train_loss_sum += loss.item() * bsz
            train_samples += bsz

        scheduler_sc.step()
        train_sc_loss = train_loss_sum / train_samples

        # Evaluate Stage 1 validation contrastive loss
        model.eval()
        val_loss_sum, val_samples = 0.0, 0
        with torch.no_grad():
            for (v1, v2), y in val_sc_loader:
                bsz = y.size(0)
                v1 = v1.to(device, non_blocking=True)
                v2 = v2.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                images = torch.cat([v1, v2], dim=0)
                proj = model.forward_proj(images)
                f1, f2 = torch.split(proj, [bsz, bsz], dim=0)
                features = torch.stack([f1, f2], dim=1)
                loss = supcon_criterion(features, y)
                val_loss_sum += loss.item() * bsz
                val_samples += bsz

        val_sc_loss = val_loss_sum / val_samples
        sc_history.append({"epoch": epoch, "train_sc_loss": train_sc_loss, "val_sc_loss": val_sc_loss})

        saved_tag = ""
        if val_sc_loss < best_sc_val_loss:
            best_sc_val_loss = val_sc_loss
            best_encoder_state = {k: v.cpu().clone() for k, v in model.encoder.state_dict().items()}
            saved_tag = " [Best Encoder]"

        print(
            f"[Stage 1] Epoch {epoch:02d}/{args.sc_epochs:02d} | "
            f"Train SupCon Loss: {train_sc_loss:.4f} | "
            f"Val SupCon Loss: {val_sc_loss:.4f}{saved_tag}"
        )

    # Restore best Stage 1 encoder and freeze it for Stage 2 linear classifier training
    model.encoder.load_state_dict(best_encoder_state)
    for param in model.encoder.parameters():
        param.requires_grad = False
    for param in model.projector.parameters():
        param.requires_grad = False

    ce_loaders, _ = get_dataloaders(
        batch_size=args.batch_size,
        two_crop=False,
        num_workers=args.num_workers,
    )
    ce_criterion = nn.CrossEntropyLoss()
    optimizer_cls = torch.optim.AdamW(model.classifier.parameters(), lr=args.cls_lr, weight_decay=1e-4)
    scheduler_cls = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer_cls, T_max=args.cls_epochs, eta_min=1e-5
    )

    best_val_f1 = -1.0
    cls_history = []

    print(f"\n=== Stage 2: Frozen-Encoder Linear Classifier | Backbone: {args.backbone} ===")
    for epoch in range(1, args.cls_epochs + 1):
        model.encoder.eval()
        model.classifier.train()
        running_loss = 0.0

        for x, y in ce_loaders["train"]:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer_cls.zero_grad(set_to_none=True)
            with torch.no_grad():
                feats = model.forward_features(x)
            logits = model.classifier(feats)
            loss = ce_criterion(logits, y)

            loss.backward()
            optimizer_cls.step()
            running_loss += loss.item() * x.size(0)

        scheduler_cls.step()
        train_cls_loss = running_loss / len(ce_loaders["train"].dataset)
        val_metrics = evaluate_classifier(model, ce_loaders["val"], ce_criterion, device)

        cls_history.append(
            {
                "epoch": epoch,
                "train_loss": train_cls_loss,
                "val_loss": val_metrics["loss"],
                "val_acc": val_metrics["acc"],
                "val_macro_f1": val_metrics["macro_f1"],
            }
        )

        saved_tag = ""
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            torch.save(
                {
                    "backbone": args.backbone,
                    "method": "supcon",
                    "epoch": epoch,
                    "val_macro_f1": best_val_f1,
                    "best_sc_val_loss": best_sc_val_loss,
                    "state_dict": model.state_dict(),
                },
                ckpt_path,
            )
            saved_tag = " [Saved Best]"

        print(
            f"[Stage 2] Epoch {epoch:02d}/{args.cls_epochs:02d} | "
            f"Train CE Loss: {train_cls_loss:.4f} | "
            f"Val Acc: {val_metrics['acc']*100:.2f}% | "
            f"Val Macro-F1: {val_metrics['macro_f1']*100:.2f}%{saved_tag}"
        )

    elapsed = time.time() - start_time
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": vars(args),
                "best_sc_val_loss": best_sc_val_loss,
                "best_val_macro_f1": best_val_f1,
                "stage1_history": sc_history,
                "stage2_history": cls_history,
            },
            f,
            indent=2,
        )

    print(f"\nFinished in {elapsed/60:.2f} min | Best Val Macro-F1: {best_val_f1*100:.2f}% -> {ckpt_path}\n")


if __name__ == "__main__":
    main()