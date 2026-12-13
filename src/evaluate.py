import csv
import os
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

from src.dataset import get_dataloaders, prepare_or_load_splits
from src.losses import compute_energy_score, compute_msp_score, compute_ood_metrics
from src.models import build_model


@torch.no_grad()
def extract_outputs(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> dict[str, np.ndarray]:
    model.eval()
    all_feats, all_logits, all_targets = [], [], []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        feats = model.forward_features(x)
        logits = model.classifier(feats)

        all_feats.append(feats.cpu().numpy())
        all_logits.append(logits.cpu().numpy())
        all_targets.append(y.numpy())

    return {
        "features": np.concatenate(all_feats, axis=0),
        "logits": np.concatenate(all_logits, axis=0),
        "targets": np.concatenate(all_targets, axis=0),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs("results", exist_ok=True)

    loaders, meta = get_dataloaders(batch_size=256, two_crop=False, num_workers=2)
    split_data = prepare_or_load_splits()
    ood_class_names = split_data["ood_class_names"]

    # Identify which OOD test samples are 3-defect vs 4-defect mixtures
    # In prepare_or_load_splits(), OOD targets are stored as -(ood_idx + 1)
    ood_raw_targets = split_data["targets"][split_data["ood_test_idx"]]
    ood_decoded_idx = -ood_raw_targets - 1
    ood_num_defects = np.array([ood_class_names[i].count("+") + 1 for i in ood_decoded_idx])
    mask_3mix = ood_num_defects == 3
    mask_4mix = ood_num_defects == 4

    backbones = ["resnet18", "convnext_tiny", "vit_tiny"]
    methods = ["ce", "supcon"]

    benchmark_rows = []
    per_class_rows = []
    artifacts = {
        "id_targets": loaders["id_test"].dataset.y,
        "ood_num_defects": ood_num_defects,
        "id_class_names": np.array(meta["id_class_names"], dtype=object),
        "ood_class_names": np.array(ood_class_names, dtype=object),
    }

    print(f"=== Evaluating Checkpoints on ID Test ({len(loaders['id_test'].dataset)}) & OOD Test ({len(loaders['ood_test'].dataset)}) ===\n")
    header = (
        f"{'Backbone':<14} | {'Train':<6} | {'OOD Score':<9} | "
        f"{'ID Acc':>7} | {'ID Macro-F1':>11} | {'AUROC':>7} | {'FPR@95':>7} | "
        f"{'3-Mix AUROC':>11} | {'4-Mix AUROC':>11}"
    )
    print(header)
    print("-" * len(header))

    for backbone in backbones:
        for method in methods:
            ckpt_path = os.path.join("checkpoints", f"{backbone}_{method}.pt")
            if not os.path.exists(ckpt_path):
                print(f"[Warning] Missing checkpoint: {ckpt_path}")
                continue

            ckpt = torch.load(ckpt_path, map_location=device)
            model = build_model(backbone, num_classes=meta["num_classes"]).to(device)
            model.load_state_dict(ckpt["state_dict"])

            id_out = extract_outputs(model, loaders["id_test"], device)
            ood_out = extract_outputs(model, loaders["ood_test"], device)

            id_logits_t = torch.from_numpy(id_out["logits"])
            ood_logits_t = torch.from_numpy(ood_out["logits"])

            id_preds = np.argmax(id_out["logits"], axis=1)
            id_true = id_out["targets"]

            id_acc = float(accuracy_score(id_true, id_preds))
            id_f1 = float(f1_score(id_true, id_preds, average="macro"))
            class_f1s = f1_score(id_true, id_preds, average=None)

            per_class_row = {"backbone": backbone, "method": method, "macro_f1": id_f1}
            for cname, score in zip(meta["id_class_names"], class_f1s):
                per_class_row[cname] = float(score)
            per_class_rows.append(per_class_row)

            id_energy = compute_energy_score(id_logits_t, temperature=1.0).numpy()
            ood_energy = compute_energy_score(ood_logits_t, temperature=1.0).numpy()
            id_msp = compute_msp_score(id_logits_t).numpy()
            ood_msp = compute_msp_score(ood_logits_t).numpy()

            # Save embeddings & scores for UMAP and histogram plots
            prefix = f"{backbone}_{method}"
            artifacts[f"{prefix}_id_feats"] = id_out["features"]
            artifacts[f"{prefix}_ood_feats"] = ood_out["features"]
            artifacts[f"{prefix}_id_preds"] = id_preds
            artifacts[f"{prefix}_id_energy"] = id_energy
            artifacts[f"{prefix}_ood_energy"] = ood_energy
            artifacts[f"{prefix}_id_msp"] = id_msp
            artifacts[f"{prefix}_ood_msp"] = ood_msp

            # Evaluate MSP for CE baselines, and Energy for both CE and SupCon
            scorers = [("MSP", id_msp, ood_msp), ("Energy", id_energy, ood_energy)] if method == "ce" else [("Energy", id_energy, ood_energy)]

            for scorer_name, id_s, ood_s in scorers:
                overall = compute_ood_metrics(id_s, ood_s)
                m3 = compute_ood_metrics(id_s, ood_s[mask_3mix])
                m4 = compute_ood_metrics(id_s, ood_s[mask_4mix])

                row = {
                    "backbone": backbone,
                    "train_method": method.upper(),
                    "ood_scorer": scorer_name,
                    "id_acc": round(id_acc * 100, 2),
                    "id_macro_f1": round(id_f1 * 100, 2),
                    "ood_auroc": round(overall["auroc"] * 100, 2),
                    "ood_fpr95": round(overall["fpr95"] * 100, 2),
                    "auroc_3mix": round(m3["auroc"] * 100, 2),
                    "fpr95_3mix": round(m3["fpr95"] * 100, 2),
                    "auroc_4mix": round(m4["auroc"] * 100, 2),
                    "fpr95_4mix": round(m4["fpr95"] * 100, 2),
                }
                benchmark_rows.append(row)

                print(
                    f"{backbone:<14} | {method.upper():<6} | {scorer_name:<9} | "
                    f"{row['id_acc']:>6.2f}% | {row['id_macro_f1']:>10.2f}% | "
                    f"{row['ood_auroc']:>6.2f}% | {row['ood_fpr95']:>6.2f}% | "
                    f"{row['auroc_3mix']:>10.2f}% | {row['auroc_4mix']:>10.2f}%"
                )

    bench_csv = os.path.join("results", "benchmark_metrics.csv")
    with open(bench_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(benchmark_rows[0].keys()))
        writer.writeheader()
        writer.writerows(benchmark_rows)

    class_csv = os.path.join("results", "per_class_f1.csv")
    with open(class_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_class_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_class_rows)

    artifacts_path = os.path.join("results", "eval_artifacts.npz")
    np.savez_compressed(artifacts_path, **artifacts)

    print(f"\nSaved benchmark table -> {bench_csv}")
    print(f"Saved per-class F1    -> {class_csv}")
    print(f"Saved latent vectors  -> {artifacts_path}")


if __name__ == "__main__":
    main()