import csv
import os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

from src.dataset import get_dataloaders
from src.models import build_model

try:
    import umap
    HAS_UMAP = True
except ImportError:
    from sklearn.manifold import TSNE
    HAS_UMAP = False

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
    }
)


def read_csv(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_fig(fig: plt.Figure, stem: str, out_dir: str = "figures") -> None:
    png_path = os.path.join(out_dir, f"{stem}.png")
    pdf_path = os.path.join(out_dir, f"{stem}.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {png_path} & {pdf_path}")


@torch.no_grad()
def compute_cosine_proto_scores(
    backbone: str,
    method: str,
    artifacts: dict,
    loaders: dict,
    num_classes: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    ckpt = torch.load(os.path.join("checkpoints", f"{backbone}_{method}.pt"), map_location=device)
    model = build_model(backbone, num_classes=num_classes).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    train_feats, train_targets = [], []
    for x, y in loaders["train"]:
        h = F.normalize(model.forward_features(x.to(device, non_blocking=True)), dim=1)
        train_feats.append(h.cpu().numpy())
        train_targets.append(y.numpy())
    train_h = np.concatenate(train_feats, axis=0)
    train_y = np.concatenate(train_targets, axis=0)

    prototypes = []
    for c in range(num_classes):
        p = train_h[train_y == c].mean(axis=0)
        prototypes.append(p / (np.linalg.norm(p) + 1e-12))
    prototypes = np.stack(prototypes, axis=0)

    prefix = f"{backbone}_{method}"
    id_h = artifacts[f"{prefix}_id_feats"]
    id_h = id_h / (np.linalg.norm(id_h, axis=1, keepdims=True) + 1e-12)
    ood_h = artifacts[f"{prefix}_ood_feats"]
    ood_h = ood_h / (np.linalg.norm(ood_h, axis=1, keepdims=True) + 1e-12)

    id_dist = 1.0 - np.max(id_h @ prototypes.T, axis=1)
    ood_dist = 1.0 - np.max(ood_h @ prototypes.T, axis=1)
    return id_dist, ood_dist


def plot_fig1_benchmark(bench_rows: list[dict], hyper_rows: list[dict]) -> None:
    backbones = ["resnet18", "convnext_tiny", "vit_tiny"]
    labels = ["ResNet-18", "ConvNeXt-Tiny", "ViT-Tiny"]

    def lookup(rows, b, train, scorer, key):
        for r in rows:
            if r["backbone"] == b and r["train_method"] == train and r["ood_scorer"] == scorer:
                return float(r[key])
        return 0.0

    configs = [
        ("CE + MSP", bench_rows, "CE", "MSP", "#94A3B8"),
        ("CE + Logit Energy", bench_rows, "CE", "Energy", "#3B82F6"),
        ("SupCon + Logit Energy", bench_rows, "SUPCON", "Energy", "#F59E0B"),
        ("SupCon + Cosine-Proto (Ours)", hyper_rows, "SUPCON", "Cosine-Proto", "#10B981"),
    ]

    x = np.arange(len(backbones))
    width = 0.19

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for panel_idx, (metric_key, title, ylabel) in enumerate(
        [
            ("ood_auroc", "(a) Open-Set AUROC (% ↑)", "AUROC (%)"),
            ("ood_fpr95", "(b) False Positive Rate at 95% TPR (% ↓)", "FPR@95 (%)"),
        ]
    ):
        ax = axes[panel_idx]
        for idx, (cname, src_rows, tr, sc, color) in enumerate(configs):
            vals = [lookup(src_rows, b, tr, sc, metric_key) for b in backbones]
            bars = ax.bar(x + (idx - 1.5) * width, vals, width, label=cname, color=color, edgecolor="black", linewidth=0.5)
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + (0.6 if panel_idx == 0 else 1.2),
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    rotation=90 if panel_idx == 0 else 0,
                )

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        if panel_idx == 0:
            ax.set_ylim(60, 106)
        else:
            ax.set_ylim(0, 92)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=4, frameon=True, bbox_to_anchor=(0.5, 1.06))
    plt.tight_layout()
    save_fig(fig, "fig1_ood_benchmark")


def plot_fig2_distributions(artifacts: dict, id_cos: np.ndarray, ood_cos: np.ndarray) -> None:
    ood_n = artifacts["ood_num_defects"]
    m3 = ood_n == 3
    m4 = ood_n == 4

    id_energy = artifacts["convnext_tiny_ce_id_energy"]
    ood_energy = artifacts["convnext_tiny_ce_ood_energy"]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6))

    # Left: ConvNeXt-Tiny CE + Logit Energy
    ax = axes[0]
    ax.hist(id_energy, bins=45, density=True, alpha=0.55, color="#2563EB", label="Known ID (22 Classes)")
    ax.hist(ood_energy[m3], bins=45, density=True, alpha=0.50, color="#F59E0B", label="Unseen OOD: 3-Mix")
    ax.hist(ood_energy[m4], bins=45, density=True, alpha=0.50, color="#DC2626", label="Unseen OOD: 4-Mix")
    ax.set_title("(a) ConvNeXt-Tiny: CE + Logit Energy\n(AUROC: 91.62% | FPR@95: 53.00%)", fontweight="bold")
    ax.set_xlabel("Free Energy Score E(x) [Higher = More Novel]")
    ax.set_ylabel("Density")
    ax.grid(linestyle="--", alpha=0.35)
    ax.legend(frameon=True)

    # Right: ConvNeXt-Tiny SupCon + Cosine-Proto
    ax = axes[1]
    ax.hist(id_cos, bins=45, density=True, alpha=0.55, color="#2563EB", label="Known ID (22 Classes)")
    ax.hist(ood_cos[m3], bins=45, density=True, alpha=0.50, color="#F59E0B", label="Unseen OOD: 3-Mix")
    ax.hist(ood_cos[m4], bins=45, density=True, alpha=0.50, color="#DC2626", label="Unseen OOD: 4-Mix")
    ax.set_title("(b) ConvNeXt-Tiny: SupCon + Cosine-Proto (Ours)\n(AUROC: 98.32% | FPR@95: 6.61%)", fontweight="bold")
    ax.set_xlabel("Hyperspherical Cosine Distance [Higher = More Novel]")
    ax.set_ylabel("Density")
    ax.grid(linestyle="--", alpha=0.35)
    ax.legend(frameon=True)

    plt.tight_layout()
    save_fig(fig, "fig2_score_distributions")


def plot_fig3_latent_space(artifacts: dict) -> None:
    rng = np.random.default_rng(42)
    id_y = artifacts["id_targets"]
    ood_n = artifacts["ood_num_defects"]

    # Subsample for crisp, fast 2D manifold projection
    id_idx = rng.choice(len(id_y), size=min(1500, len(id_y)), replace=False)
    ood3_idx = rng.choice(np.where(ood_n == 3)[0], size=750, replace=False)
    ood4_idx = rng.choice(np.where(ood_n == 4)[0], size=500, replace=False)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    proj_label = "UMAP" if HAS_UMAP else "t-SNE"

    for ax, (method, title) in zip(
        axes,
        [
            ("ce", f"(a) ConvNeXt-Tiny (Cross-Entropy) — {proj_label}"),
            ("supcon", f"(b) ConvNeXt-Tiny (SupCon) — {proj_label}"),
        ],
    ):
        id_h = artifacts[f"convnext_tiny_{method}_id_feats"][id_idx]
        ood3_h = artifacts[f"convnext_tiny_{method}_ood_feats"][ood3_idx]
        ood4_h = artifacts[f"convnext_tiny_{method}_ood_feats"][ood4_idx]

        # L2-normalize features before projection
        all_h = np.vstack([id_h, ood3_h, ood4_h])
        all_h = all_h / (np.linalg.norm(all_h, axis=1, keepdims=True) + 1e-12)

        if HAS_UMAP:
            reducer = umap.UMAP(n_neighbors=25, min_dist=0.15, metric="cosine", random_state=42)
        else:
            reducer = TSNE(n_components=2, perplexity=35, metric="cosine", init="pca", random_state=42)
        emb = reducer.fit_transform(all_h)

        n_id = len(id_h)
        n_o3 = len(ood3_h)
        e_id = emb[:n_id]
        e_o3 = emb[n_id : n_id + n_o3]
        e_o4 = emb[n_id + n_o3 :]

        ax.scatter(e_id[:, 0], e_id[:, 1], c=id_y[id_idx], cmap="tab20", s=9, alpha=0.75, label="Known ID (22 Classes)")
        ax.scatter(e_o3[:, 0], e_o3[:, 1], c="#F59E0B", marker="^", s=12, alpha=0.55, label="Unseen 3-Mix OOD")
        ax.scatter(e_o4[:, 0], e_o4[:, 1], c="#DC2626", marker="x", s=14, alpha=0.65, label="Unseen 4-Mix OOD")
        ax.set_title(title, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(loc="best", frameon=True, markerscale=1.4)

    plt.tight_layout()
    save_fig(fig, "fig3_latent_space")


def plot_fig4_confusion_matrix(artifacts: dict) -> None:
    y_true = artifacts["id_targets"]
    y_pred = artifacts["resnet18_ce_id_preds"]
    class_names = [
        name.split("(")[-1].rstrip(")") if "(" in name else name
        for name in artifacts["id_class_names"]
    ]

    cm = confusion_matrix(y_true, y_pred, normalize="true") * 100.0
    fig, ax = plt.subplots(figsize=(7.6, 6.4))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=7.5)
    ax.set_yticklabels(class_names, fontsize=7.5)
    ax.set_xlabel("Predicted Class", fontweight="bold")
    ax.set_ylabel("True Class", fontweight="bold")
    ax.set_title("ResNet-18 Closed-Set Normalized Confusion Matrix (% | ID Acc: 99.14%)", fontweight="bold")

    for i in range(len(class_names)):
        val = cm[i, i]
        ax.text(
            i,
            i,
            f"{val:.0f}",
            ha="center",
            va="center",
            color="white" if val > 55 else "black",
            fontsize=6.5,
            fontweight="bold",
        )

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row-Normalized Recall (%)")
    plt.tight_layout()
    save_fig(fig, "fig4_confusion_matrix")


def main():
    os.makedirs("figures", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bench_rows = read_csv("results/benchmark_metrics.csv")
    hyper_rows = read_csv("results/hypersphere_metrics.csv")
    artifacts = dict(np.load("results/eval_artifacts.npz", allow_pickle=True))
    loaders, meta = get_dataloaders(batch_size=256, two_crop=False, num_workers=2)

    id_cos, ood_cos = compute_cosine_proto_scores(
        "convnext_tiny", "supcon", artifacts, loaders, meta["num_classes"], device
    )

    plot_fig1_benchmark(bench_rows, hyper_rows)
    plot_fig2_distributions(artifacts, id_cos, ood_cos)
    plot_fig3_latent_space(artifacts)
    plot_fig4_confusion_matrix(artifacts)


if __name__ == "__main__":
    main()