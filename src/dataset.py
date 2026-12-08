import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

RAW_DATA_PATH = os.path.join("data", "raw", "Wafer_Map_Datasets.npz")
SPLIT_CACHE_PATH = os.path.join("data", "processed", "mixedwm38_splits.npz")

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
    """Convert an 8-bit multi-hot vector into (class_name, num_defects)."""
    active_idx = np.where(binary_vec == 1)[0]
    num_defects = len(active_idx)
    if num_defects == 0:
        return "Normal", 0
    if num_defects == 1:
        return DEFECT_NAMES[active_idx[0]], 1
    return "+".join(SHORT_NAMES[i] for i in active_idx), num_defects


def encode_dual_channel(wafer_map: np.ndarray) -> np.ndarray:
    """
    Convert a (H, W) wafer map with values {0, 1, 2, 3} into (2, H, W) float32:
      - Channel 0: Valid die mask (1 inside circular wafer, 0 outside)
      - Channel 1: Defective die mask (1 where pixel >= 2, 0 otherwise)
    """
    valid_mask = (wafer_map > 0).astype(np.float32)
    defect_mask = (wafer_map >= 2).astype(np.float32)
    return np.stack([valid_mask, defect_mask], axis=0)


def apply_wafer_symmetry(tensor_2ch: torch.Tensor) -> torch.Tensor:
    """
    Apply random dihedral D4 symmetry transforms (90-deg rotations + flips)
    that preserve circular wafer geometry and defect class semantics.
    Input shape: (2, H, W)
    """
    k = int(torch.randint(0, 4, (1,)).item())
    if k > 0:
        tensor_2ch = torch.rot90(tensor_2ch, k=k, dims=(1, 2))
    if torch.rand(1).item() < 0.5:
        tensor_2ch = torch.flip(tensor_2ch, dims=(2,))  # Horizontal flip
    if torch.rand(1).item() < 0.5:
        tensor_2ch = torch.flip(tensor_2ch, dims=(1,))  # Vertical flip
    return tensor_2ch.contiguous()


def prepare_or_load_splits(
    raw_path: str = RAW_DATA_PATH,
    cache_path: str = SPLIT_CACHE_PATH,
    seed: int = 42,
) -> dict:
    """
    Build or load deterministic stratified splits:
      - ID (22 classes: Normal, 8 Single, 13 Two-Mixed) -> 80% Train / 10% Val / 10% ID Test
      - OOD (16 classes: 12 Three-Mixed, 4 Four-Mixed) -> 100% OOD Test
    """
    raw = np.load(raw_path, allow_pickle=True)
    X = raw["arr_0"].astype(np.uint8)
    Y = raw["arr_1"].astype(np.uint8)

    if os.path.exists(cache_path):
        cached = np.load(cache_path, allow_pickle=True)
        return {
            "X": X,
            "Y_raw": Y,
            "train_idx": cached["train_idx"],
            "val_idx": cached["val_idx"],
            "id_test_idx": cached["id_test_idx"],
            "ood_test_idx": cached["ood_test_idx"],
            "targets": cached["targets"],
            "id_class_names": cached["id_class_names"].tolist(),
            "ood_class_names": cached["ood_class_names"].tolist(),
        }

    decoded = [decode_label(row) for row in Y]
    id_class_names = sorted(
        {name for (name, n_def) in decoded if n_def <= 2},
        key=lambda s: (0 if s == "Normal" else (1 if "+" not in s else 2), s),
    )
    ood_class_names = sorted(
        {name for (name, n_def) in decoded if n_def > 2},
        key=lambda s: (s.count("+"), s),
    )

    id_name_to_idx = {name: i for i, name in enumerate(id_class_names)}
    ood_name_to_idx = {name: i for i, name in enumerate(ood_class_names)}

    id_indices, id_labels = [], []
    ood_indices = []
    targets = np.full(len(X), -1, dtype=np.int64)

    for idx, (name, n_def) in enumerate(decoded):
        if n_def <= 2:
            label_id = id_name_to_idx[name]
            id_indices.append(idx)
            id_labels.append(label_id)
            targets[idx] = label_id
        else:
            ood_indices.append(idx)
            targets[idx] = -(ood_name_to_idx[name] + 1)

    id_indices = np.array(id_indices, dtype=np.int64)
    id_labels = np.array(id_labels, dtype=np.int64)
    ood_test_idx = np.array(ood_indices, dtype=np.int64)

    # 80% Train, 20% Temp (Val + ID Test)
    train_idx, temp_idx, _, temp_labels = train_test_split(
        id_indices,
        id_labels,
        test_size=0.20,
        stratify=id_labels,
        random_state=seed,
    )
    # Split 20% Temp equally into 10% Val and 10% ID Test
    val_idx, id_test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        stratify=temp_labels,
        random_state=seed,
    )

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez(
        cache_path,
        train_idx=train_idx,
        val_idx=val_idx,
        id_test_idx=id_test_idx,
        ood_test_idx=ood_test_idx,
        targets=targets,
        id_class_names=np.array(id_class_names, dtype=object),
        ood_class_names=np.array(ood_class_names, dtype=object),
    )

    return {
        "X": X,
        "Y_raw": Y,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "id_test_idx": id_test_idx,
        "ood_test_idx": ood_test_idx,
        "targets": targets,
        "id_class_names": id_class_names,
        "ood_class_names": ood_class_names,
    }


class WaferDataset(Dataset):
    """PyTorch Dataset returning dual-channel (2, 52, 52) wafer tensors."""

    def __init__(
        self,
        wafer_maps: np.ndarray,
        targets: np.ndarray,
        indices: np.ndarray,
        augment: bool = False,
        two_crop: bool = False,
    ):
        self.X = wafer_maps[indices]
        self.y = targets[indices]
        self.augment = augment
        self.two_crop = two_crop

    def __len__(self) -> int:
        return len(self.X)

    def _get_view(self, wafer_map: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(encode_dual_channel(wafer_map))
        if self.augment:
            tensor = apply_wafer_symmetry(tensor)
        return tensor

    def __getitem__(self, idx: int):
        wmap = self.X[idx]
        label = int(self.y[idx])

        if self.two_crop:
            view1 = self._get_view(wmap)
            view2 = self._get_view(wmap)
            return (view1, view2), label

        return self._get_view(wmap), label


def get_dataloaders(
    batch_size: int = 128,
    two_crop: bool = False,
    num_workers: int = 2,
) -> tuple[dict, dict]:
    """Return (dataloaders_dict, metadata_dict) ready for PyTorch training and evaluation."""
    data = prepare_or_load_splits()

    train_ds = WaferDataset(
        data["X"], data["targets"], data["train_idx"], augment=True, two_crop=two_crop
    )
    val_ds = WaferDataset(
        data["X"], data["targets"], data["val_idx"], augment=False, two_crop=False
    )
    id_test_ds = WaferDataset(
        data["X"], data["targets"], data["id_test_idx"], augment=False, two_crop=False
    )
    ood_test_ds = WaferDataset(
        data["X"], data["targets"], data["ood_test_idx"], augment=False, two_crop=False
    )

    pin = torch.cuda.is_available()
    loaders = {
        "train": DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin,
            drop_last=two_crop,
        ),
        "val": DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin,
        ),
        "id_test": DataLoader(
            id_test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin,
        ),
        "ood_test": DataLoader(
            ood_test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin,
        ),
    }
    meta = {
        "num_classes": len(data["id_class_names"]),
        "id_class_names": data["id_class_names"],
        "ood_class_names": data["ood_class_names"],
    }
    return loaders, meta


if __name__ == "__main__":
    loaders_ce, meta = get_dataloaders(batch_size=64, two_crop=False, num_workers=0)
    x_batch, y_batch = next(iter(loaders_ce["train"]))
    print(f"Known ID Classes ({meta['num_classes']}): {meta['id_class_names']}\n")
    print(f"Train samples    : {len(loaders_ce['train'].dataset)}")
    print(f"Val samples      : {len(loaders_ce['val'].dataset)}")
    print(f"ID Test samples  : {len(loaders_ce['id_test'].dataset)}")
    print(f"OOD Test samples : {len(loaders_ce['ood_test'].dataset)}")
    print(f"CE Batch shape   : {tuple(x_batch.shape)} | Labels: {tuple(y_batch.shape)} | Unique vals: {torch.unique(x_batch).tolist()}")

    loaders_sc, _ = get_dataloaders(batch_size=64, two_crop=True, num_workers=0)
    (v1, v2), y_sc = next(iter(loaders_sc["train"]))
    print(f"SupCon Views     : {tuple(v1.shape)} & {tuple(v2.shape)} | Labels: {tuple(y_sc.shape)}")