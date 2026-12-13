import csv
import os
import numpy as np
import torch
import torch.nn.functional as F

from src.dataset import get_dataloaders
from src.losses import compute_ood_metrics
from src.models import build_model


@torch.no_grad()
def get_normalized_features(model, loader, device):
    model.eval()
    feats, targets = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        h = F.normalize(model.forward_features(x), dim=1)
        feats.append(h.cpu().numpy())
        targets.append(y.numpy())
    return np.concatenate(feats, axis=0), np.concatenate(targets, axis=0)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders, meta = get_dataloaders(batch_size=256, two_crop=False, num_workers=2)
    artifacts = np.load("results/eval_artifacts.npz", allow_pickle=True)
    ood_num_defects = artifacts["ood_num_defects"]
    mask_3mix = ood_num_defects == 3
    mask_4mix = ood_num_defects == 4

    rows = []
    print(f"{'Backbone':<14} | {'Train':<6} | {'OOD Scorer':<14} | {'AUROC':>7} | {'FPR@95':>7} | {'3-Mix':>7} | {'4-Mix':>7}")
    print("-" * 80)

    for backbone in ["resnet18", "convnext_tiny", "vit_tiny"]:
        for method in ["ce", "supcon"]:
            ckpt_path = os.path.join("checkpoints", f"{backbone}_{method}.pt")
            ckpt = torch.load(ckpt_path, map_location=device)
            model = build_model(backbone, num_classes=meta["num_classes"]).to(device)
            model.load_state_dict(ckpt["state_dict"])

            # Extract L2-normalized train prototypes (22 class centroids on unit sphere)
            train_h, train_y = get_normalized_features(model, loaders["train"], device)
            prototypes = []
            for c in range(meta["num_classes"]):
                proto = train_h[train_y == c].mean(axis=0)
                proto = proto / (np.linalg.norm(proto) + 1e-12)
                prototypes.append(proto)
            prototypes = np.stack(prototypes, axis=0)  # (22, D)

            # L2-normalize saved test features
            prefix = f"{backbone}_{method}"
            id_h = artifacts[f"{prefix}_id_feats"]
            id_h = id_h / (np.linalg.norm(id_h, axis=1, keepdims=True) + 1e-12)
            ood_h = artifacts[f"{prefix}_ood_feats"]
            ood_h = ood_h / (np.linalg.norm(ood_h, axis=1, keepdims=True) + 1e-12)

            # Cosine distance to nearest known class prototype: 1 - max_c (h . mu_c)
            id_cos_dist = 1.0 - np.max(id_h @ prototypes.T, axis=1)
            ood_cos_dist = 1.0 - np.max(ood_h @ prototypes.T, axis=1)

            overall = compute_ood_metrics(id_cos_dist, ood_cos_dist)
            m3 = compute_ood_metrics(id_cos_dist, ood_cos_dist[mask_3mix])
            m4 = compute_ood_metrics(id_cos_dist, ood_cos_dist[mask_4mix])

            row = {
                "backbone": backbone,
                "train_method": method.upper(),
                "ood_scorer": "Cosine-Proto",
                "ood_auroc": round(overall["auroc"] * 100, 2),
                "ood_fpr95": round(overall["fpr95"] * 100, 2),
                "auroc_3mix": round(m3["auroc"] * 100, 2),
                "fpr95_3mix": round(m3["fpr95"] * 100, 2),
                "auroc_4mix": round(m4["auroc"] * 100, 2),
                "fpr95_4mix": round(m4["fpr95"] * 100, 2),
            }
            rows.append(row)

            print(
                f"{backbone:<14} | {method.upper():<6} | {'Cosine-Proto':<14} | "
                f"{row['ood_auroc']:>6.2f}% | {row['ood_fpr95']:>6.2f}% | "
                f"{row['auroc_3mix']:>6.2f}% | {row['auroc_4mix']:>6.2f}%"
            )

    out_csv = os.path.join("results", "hypersphere_metrics.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved hyperspherical metrics -> {out_csv}")


if __name__ == "__main__":
    main()