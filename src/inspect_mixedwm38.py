import os
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

DATA_PATH = os.path.join("data", "raw", "Wafer_Map_Datasets.npz")
FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)

DEFECT_NAMES = [
    "Center (C)",
    "Donut (D)",
    "Edge-Loc (EL)",
    "Edge-Ring (ER)",
    "Loc (L)",
    "Near-Full (NF)",
    "Scratch (S)",
    "Random (R)",
]
SHORT_NAMES = ["C", "D", "EL", "ER", "L", "NF", "S", "R"]


def decode_label(binary_vec: np.ndarray) -> tuple[str, int]:
    """Convert an 8-bit multi-hot vector into a readable class name and defect count."""
    active_idx = np.where(binary_vec == 1)[0]
    num_defects = len(active_idx)
    if num_defects == 0:
        return "Normal", 0
    if num_defects == 1:
        return DEFECT_NAMES[active_idx[0]], 1
    return "+".join(SHORT_NAMES[i] for i in active_idx), num_defects


def to_dual_channel(wafer_map: np.ndarray) -> np.ndarray:
    """
    Encode a (H, W) wafer map with values {0, 1, 2} into (2, H, W) binary channels:
      - Channel 0: Valid die mask (1 inside circular wafer, 0 outside)
      - Channel 1: Failed die mask (1 where die failed, 0 otherwise)
    """
    valid_mask = (wafer_map > 0).astype(np.float32)
    defect_mask = (wafer_map >= 2).astype(np.float32)
    return np.stack([valid_mask, defect_mask], axis=0)


def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Missing dataset at '{DATA_PATH}'.")

    raw = np.load(DATA_PATH)
    X = raw["arr_0"]  # (38015, 52, 52)
    Y = raw["arr_1"]  # (38015, 8)

    print(f"Wafer maps shape : {X.shape} | dtype: {X.dtype}")
    print(f"Labels shape     : {Y.shape} | dtype: {Y.dtype}")
    print(f"Unique pixel vals: {np.unique(X)} (0=Outside, 1=Pass, 2=Fail)\n")

    decoded = [decode_label(row) for row in Y]
    class_counts = Counter(decoded)

    id_total, ood_total = 0, 0
    print(f"{'Class Name':<22} | {'Defects':<7} | {'Split':<15} | {'Count':>6}")
    print("-" * 60)

    for (name, n_def), count in sorted(class_counts.items(), key=lambda x: (x[0][1], x[0][0])):
        split_tag = "ID (Known)" if n_def <= 2 else "OOD (Unseen)"
        if n_def <= 2:
            id_total += count
        else:
            ood_total += count
        print(f"{name:<22} | {n_def:<7} | {split_tag:<15} | {count:>6}")

    print("-" * 60)
    print(f"Total Unique Classes : {len(class_counts)}")
    print(f"In-Distribution (ID) : {id_total} wafers across {sum(1 for (_, n) in class_counts if n <= 2)} classes")
    print(f"Out-of-Dist (OOD)    : {ood_total} wafers across {sum(1 for (_, n) in class_counts if n > 2)} classes\n")

    cmap = ListedColormap(["#F8FAFC", "#94A3B8", "#DC2626", "#991B1B"])

    # 1. Normal + 8 Single Defects
    single_targets = ["Normal"] + DEFECT_NAMES
    fig, axes = plt.subplots(3, 3, figsize=(9, 9), dpi=200)
    for ax, target in zip(axes.flat, single_targets):
        idx = next(i for i, (name, _) in enumerate(decoded) if name == target)
        ax.imshow(X[idx], cmap=cmap, vmin=0, vmax=3)
        ax.set_title(target, fontsize=10, fontweight="bold")
        ax.axis("off")
    plt.suptitle("MixedWM38: Normal & 8 Single-Defect Patterns", fontsize=13, fontweight="bold")
    plt.tight_layout()
    p1 = os.path.join(FIG_DIR, "01_single_defects.png")
    plt.savefig(p1)
    plt.close()

    # 2. Examples of 2-, 3-, and 4-Defect Mixtures
    fig, axes = plt.subplots(3, 4, figsize=(11, 8), dpi=200)
    for row_idx, target_n in enumerate([2, 3, 4]):
        candidates = [(i, name) for i, (name, n) in enumerate(decoded) if n == target_n]
        seen_names, picked = set(), []
        for i, name in candidates:
            if name not in seen_names:
                seen_names.add(name)
                picked.append((i, name))
            if len(picked) == 4:
                break
        for col_idx, (i, name) in enumerate(picked):
            ax = axes[row_idx, col_idx]
            ax.imshow(X[i], cmap=cmap, vmin=0, vmax=3)
            role = "ID Known" if target_n == 2 else "OOD Unseen"
            ax.set_title(f"{name}\n({role})", fontsize=9, fontweight="bold")
            ax.axis("off")
    plt.suptitle("Mixed-Type Defect Patterns: Known (2-Mix) vs. Unseen Open-Set (3- & 4-Mix)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    p2 = os.path.join(FIG_DIR, "02_mixed_defects.png")
    plt.savefig(p2)
    plt.close()

    # 3. Dual-Channel Binary Encoding Demo
    sample_idx = next(i for i, (_, n) in enumerate(decoded) if n == 3)
    dual = to_dual_channel(X[sample_idx])
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2), dpi=200)
    axes[0].imshow(X[sample_idx], cmap=cmap, vmin=0, vmax=3)
    axes[0].set_title(f"Raw Map (0/1/2)\n{decoded[sample_idx][0]}", fontsize=10, fontweight="bold")
    axes[1].imshow(dual[0], cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Channel 0: Wafer Mask\n(Valid Die Geometry)", fontsize=10, fontweight="bold")
    axes[2].imshow(dual[1], cmap="Reds", vmin=0, vmax=1)
    axes[2].set_title("Channel 1: Defect Mask\n(Failed Die Locations)", fontsize=10, fontweight="bold")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    p3 = os.path.join(FIG_DIR, "03_dual_channel_encoding.png")
    plt.savefig(p3)
    plt.close()

    print(f"Saved inspection figures to:\n  - {p1}\n  - {p2}\n  - {p3}")


if __name__ == "__main__":
    main()