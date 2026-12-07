# Open-Set and Mixed-Type Wafer Defect Recognition

Comparative deep learning framework combining **Supervised Contrastive Learning (SupCon)** and **Energy-Based Out-of-Distribution (OOD) Detection** to classify known wafer bin map patterns while flagging unseen multi-defect combinations.

## Project Structure
- `src/` — Reusable PyTorch modules (dual-channel encoding, symmetry augmentations, backbones, `SupCon` loss, training & evaluation scripts).
- `notebooks/` — Interactive exploratory analysis and IEEE figure generation.
- `results/` — Logged closed-set (`Macro-F1`) and open-set (`AUROC`, `FPR@95`) benchmark metrics.
- `figures/` — High-DPI wafer visualizations, UMAP latent projections, and energy score distributions.
- `paper/` — 4-page IEEE conference manuscript source.