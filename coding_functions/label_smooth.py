import torch
import torch.nn as nn
import torch.nn.functional as F


class LabelSmoothLoss(nn.Module):
    """
    Cross-Entropy with Label Smoothing.

    Args:
        smoothing (float): epsilon in [0, 1). Typical values: 0.05 or 0.1
    """

    def __init__(self, smoothing: float = 0.1):
        super().__init__()
        assert 0.0 <= smoothing < 1.0
        self.smoothing = float(smoothing)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: (B, K)
            target: (B,) long

        Returns:
            scalar loss
        """
        target = target.long()
        num_classes = logits.size(-1)

        # If num_classes == 1, label smoothing doesn't make sense; fall back to standard CE-like behavior.
        if num_classes == 1 or self.smoothing == 0.0:
            return F.cross_entropy(logits, target)

        log_prob = F.log_softmax(logits, dim=-1)  # (B, K)

        # smoothed target distribution
        with torch.no_grad():
            true_dist = torch.full_like(logits, self.smoothing / (num_classes - 1))
            true_dist.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)

        loss = (-true_dist * log_prob).sum(dim=-1).mean()
        return loss
