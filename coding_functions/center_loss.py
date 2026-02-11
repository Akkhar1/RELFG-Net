import torch
import torch.nn as nn


class CenterLoss(nn.Module):
    """
    Center Loss (Wen et al., ECCV 2016)

    Encourages features of the same class to be close to a learned class center.

    Args:
        num_classes (int): number of classes.
        feat_dim (int): feature dimension.
    """

    def __init__(self, num_classes: int, feat_dim: int):
        super().__init__()
        self.num_classes = int(num_classes)
        self.feat_dim = int(feat_dim)

        # Do NOT force .cuda() here — let the caller move the module to device.
        self.centers = nn.Parameter(torch.randn(self.num_classes, self.feat_dim))

    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: feature matrix, shape (B, D)
            labels: ground-truth labels, shape (B,)

        Returns:
            Scalar center loss.
        """
        device = x.device
        B = x.size(0)

        # (B, 1) -> (B, K)
        x2 = (x ** 2).sum(dim=1, keepdim=True).expand(B, self.num_classes)

        # (K, 1) -> (K, B) -> (B, K)
        c2 = (self.centers ** 2).sum(dim=1, keepdim=True).t().expand(B, self.num_classes)

        # distmat = ||x||^2 + ||c||^2 - 2 x·c
        distmat = x2 + c2
        distmat.addmm_(x, self.centers.t(), beta=1.0, alpha=-2.0)

        # mask for correct class
        classes = torch.arange(self.num_classes, device=device).long()
        labels = labels.long().view(-1, 1).expand(B, self.num_classes)
        mask = labels.eq(classes.view(1, -1))

        # only true-class distances
        dist = distmat * mask.float()

        # safe clamp
        loss = dist.clamp(min=1e-12, max=1e12).sum() / B
        return loss
