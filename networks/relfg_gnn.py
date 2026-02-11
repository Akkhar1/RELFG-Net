import torch
import torch.nn as nn
import torch.nn.functional as F

class RELFG_GCN(nn.Module):
    def __init__(self, d, hidden=None, layers=2, dropout=0.1, out_norm=True, residual=True):
        super().__init__()
        hidden = hidden or d
        self.layers = int(layers)
        self.dropout = float(dropout)
        self.out_norm = bool(out_norm)
        self.residual = bool(residual)

        self.fc1 = nn.Linear(d, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, d, bias=False) if self.layers > 1 else None

    def forward(self, C, A):
        # 1) aggregate neighbors
        H = A @ C
        H = self.fc1(H)

        # optional dropout even for 1-layer case
        H = F.relu(H)
        H = F.dropout(H, p=self.dropout, training=self.training)

        if self.fc2 is not None:
            H = A @ H
            H = self.fc2(H)

        # residual skip
        if self.residual:
            H = H + C

        # normalize for cosine graph stability
        if self.out_norm:
            H = F.normalize(H, dim=1)

        return H
