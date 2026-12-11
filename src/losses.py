import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve


class SupConLoss(nn.Module):
    """
    Supervised Contrastive Learning Loss (Khosla et al., NeurIPS 2020).
    Expects L2-normalized features of shape (batch_size, n_views, proj_dim)
    and class labels of shape (batch_size,).
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if features.ndim != 3:
            raise ValueError(f"Expected 3D tensor (B, n_views, D), got {tuple(features.shape)}")

        device = features.device
        batch_size, n_views, _ = features.shape

        labels = labels.contiguous().view(-1, 1)
        if labels.shape[0] != batch_size:
            raise ValueError("Number of labels does not match batch size.")

        # Positive pair mask: 1 where two samples share the same class label
        mask = torch.eq(labels, labels.T).float().to(device)

        # Concatenate all views: (batch_size * n_views, D)
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)

        # Compute pairwise cosine similarities scaled by temperature
        anchor_dot_contrast = torch.div(
            torch.matmul(contrast_feature, contrast_feature.T),
            self.temperature,
        )
        # Subtract max logit per row for numerical stability
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # Tile mask across views and remove self-contrast pairs on the diagonal
        mask = mask.repeat(n_views, n_views)
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size * n_views, device=device).view(-1, 1),
            0,
        )
        mask = mask * logits_mask

        # Compute log-probabilities over all non-self pairs
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-12)

        # Average log-likelihood over positive pairs per anchor (guard against 0-positive edge case)
        pos_per_row = mask.sum(1)
        valid_rows = pos_per_row > 0
        mean_log_prob_pos = (mask[valid_rows] * log_prob[valid_rows]).sum(1) / pos_per_row[valid_rows]

        loss = -mean_log_prob_pos.mean()
        return loss


@torch.no_grad()
def compute_energy_score(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """
    Compute Helmholtz free energy OOD anomaly score:
      E(x) = -T * logsumexp(logits / T)
    Higher (less negative) values indicate higher OOD novelty.
    """
    return -temperature * torch.logsumexp(logits / temperature, dim=1)


@torch.no_grad()
def compute_msp_score(logits: torch.Tensor) -> torch.Tensor:
    """
    Compute Maximum Softmax Probability (MSP) anomaly score:
      1 - max_k softmax(logits)_k
    Higher values indicate higher OOD novelty (matching compute_energy_score sign convention).
    """
    probs = F.softmax(logits, dim=1)
    max_probs, _ = torch.max(probs, dim=1)
    return 1.0 - max_probs


def compute_ood_metrics(id_scores: np.ndarray, ood_scores: np.ndarray) -> dict[str, float]:
    """
    Evaluate OOD detection performance where higher score = more likely OOD:
      - AUROC: Area Under the ROC Curve (higher is better, max 1.0)
      - FPR@95: False Positive Rate on ID wafers when 95% of OOD wafers are caught (lower is better)
    """
    y_true = np.concatenate([np.zeros_like(id_scores), np.ones_like(ood_scores)])
    y_scores = np.concatenate([id_scores, ood_scores])

    auroc = float(roc_auc_score(y_true, y_scores))
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    idx_95 = np.where(tpr >= 0.95)[0][0]
    fpr_at_95 = float(fpr[idx_95])

    return {"auroc": auroc, "fpr95": fpr_at_95}


if __name__ == "__main__":
    torch.manual_seed(42)
    criterion = SupConLoss(temperature=0.07)
    feats = F.normalize(torch.randn(16, 2, 128), dim=2)
    labels = torch.randint(0, 5, (16,))
    loss_val = criterion(feats, labels)
    print(f"SupConLoss sanity check : {loss_val.item():.4f}")

    id_logits = torch.randn(200, 22)
    id_logits[:, 0] += 4.0  # Confident ID predictions
    ood_logits = torch.randn(200, 22) * 0.5  # Flat uncertain OOD logits

    id_e = compute_energy_score(id_logits).numpy()
    ood_e = compute_energy_score(ood_logits).numpy()
    metrics = compute_ood_metrics(id_e, ood_e)
    print(f"Energy OOD sanity check : AUROC = {metrics['auroc']:.4f} | FPR@95 = {metrics['fpr95']:.4  f}")