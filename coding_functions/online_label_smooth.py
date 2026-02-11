"""
Reference:
    Delving Deep into Label Smoothing (Online Label Smoothing idea).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class OnlineLabelSmoothing(nn.Module):
    def __init__(self, num_classes: int = 10, use_gpu: bool = False):
        super().__init__()
        self.num_classes = int(num_classes)

        # Use buffers so they move with .to(device) and save in checkpoints
        self.register_buffer("matrix", torch.zeros(self.num_classes, self.num_classes))
        self.register_buffer("grad", torch.zeros(self.num_classes, self.num_classes))
        self.register_buffer("count", torch.zeros(self.num_classes, 1))

        # Do NOT force cuda here; it will run on whatever device logits are on
        self.ce_criterion = nn.CrossEntropyLoss()

        if use_gpu:
            self.cuda()

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: (B, K)
            target: (B,)
        """
        target = target.view(-1).long()
        device = logits.device

        # Ensure buffers are on same device (in case model was moved after init)
        if self.matrix.device != device:
            self.matrix = self.matrix.to(device)
            self.grad = self.grad.to(device)
            self.count = self.count.to(device)

        if self.training:
            with torch.no_grad():
                p = F.softmax(logits.detach(), dim=1)          # (B, K)
                pred = p.argmax(dim=1)                         # (B,)
                correct_mask = pred.eq(target)                 # (B,)

                if correct_mask.any():
                    correct_p = p[correct_mask]                # (Nc, K)
                    correct_label = target[correct_mask]       # (Nc,)

                    # accumulate distribution for each correctly predicted class
                    self.grad.index_add_(0, correct_label, correct_p)
                    self.count.index_add_(
                        0,
                        correct_label,
                        logits.new_ones((correct_label.numel(), 1))
                    )

        # OLS soft targets from matrix
        logprobs = F.log_softmax(logits, dim=-1)               # (B, K)
        softlabel = self.matrix[target]                        # (B, K)
        ols_loss = (-softlabel * logprobs).sum(dim=-1).mean()

        ce_loss = self.ce_criterion(logits, target)

        # Mix CE and OLS (your original behavior)
        loss = 0.5 * ce_loss + 0.5 * ols_loss
        return loss

    def update(self):
        """
        Call once per epoch (after validation or after training epoch),
        so matrix becomes the averaged distribution for each class.
        """
        with torch.no_grad():
            idx = torch.where(self.count.squeeze(1) > 0)[0]
            if idx.numel() > 0:
                self.grad[idx] = self.grad[idx] / self.count[idx]

            # reset matrix then normalize grad rows into probabilities
            self.matrix.zero_()
            row_sum = self.grad.sum(dim=1, keepdim=True)       # (K,1)
            idx2 = torch.where(row_sum.squeeze(1) > 0)[0]
            if idx2.numel() > 0:
                self.matrix[idx2] = self.grad[idx2] / row_sum[idx2]

            # reset accumulators
            self.grad.zero_()
            self.count.zero_()
