import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from networks.relfg_gnn import RELFG_GCN
except Exception:
    RELFG_GCN = None


def _safe_exp(x, clamp_val=10.0):
    # prevent overflow in exp
    return torch.exp(torch.clamp(x, -clamp_val, clamp_val))


class RELFG(nn.Module):
    """
    RELFG loss module (single-label training path):

    Maintains online class feature centers:
      - centers: (K, d)
      - sum_feats: accumulated feature sums per class
      - counts: accumulated counts per class

    Loss terms (optional):
      - Online Center Loss (OCL): pulls sample features toward class center
      - Relational loss (graph): aligns sample-to-class similarity with class-to-class relations
        (relations optionally refined by a learnable GNN over class centers)
    """

    def __init__(self, conf, feat_dim: int, use_gpu: bool = False):
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.num_classes = int(conf.num_class)

        # Start epoch for enabling relational regularization
        self.start_relfg = getattr(conf, "start_relfg", getattr(conf, "start_dtrg", 1))

        # options
        self.ocl = bool(conf.ocl)
        self.weight_cent = float(conf.weight_cent)
        self.graph = bool(conf.graph)
        self.distmethod = str(conf.distmethod)
        self.tau = float(conf.tau)
        self.eta = float(conf.eta)

        # RELFG GNN flags
        self.use_relfg = bool(getattr(conf, "use_relfg", False))
        self.relfg_topk = int(getattr(conf, "relfg_topk", 10))
        self.relfg_layers = int(getattr(conf, "relfg_layers", 2))
        self.relfg_dropout = float(getattr(conf, "relfg_dropout", 0.1))
        self.relfg_hidden = int(getattr(conf, "relfg_hidden", 0))  # 0 => use feat_dim

        # --- buffers (important for resume + device moves) ---
        self.register_buffer("centers", torch.randn(self.num_classes, self.feat_dim))
        self.register_buffer("sum_feats", torch.zeros(self.num_classes, self.feat_dim))
        self.register_buffer("counts", torch.zeros(self.num_classes, 1))

        # Learnable GNN (optional)
        self.relfg_gnn = None
        if self.use_relfg:
            if RELFG_GCN is None:
                raise ImportError(
                    "RELFG_GCN not found. Create networks/relfg_gnn.py and define RELFG_GCN."
                )
            self.relfg_gnn = RELFG_GCN(
                d=self.feat_dim,
                hidden=self.relfg_hidden,
                layers=self.relfg_layers,
                dropout=self.relfg_dropout,
            )

        # Baseline (detached) graph cached for fast training when not using GNN refinement
        self.register_buffer("baseline_graph", self._cosine_graph(self.centers).detach())

        if use_gpu:
            self.cuda()

    # -------------------------
    # Helpers
    # -------------------------
    def _normalize(self, X, eps=1e-12):
        return X / (X.norm(dim=1, keepdim=True) + eps)

    def _cosine_graph(self, C):
        Cn = self._normalize(C)
        return Cn @ Cn.t()  # (K,K)

    def _build_adj_topk(self, C, topk=10, add_self_loop=True):
        """
        Build row-normalized top-k adjacency based on cosine similarity between centers.
        """
        S = self._cosine_graph(C)  # (K,K)

        # optional: remove negative edges
        S = torch.clamp(S, min=0.0)

        K = S.size(0)
        topk = max(1, min(int(topk), K))

        vals, idx = torch.topk(S, k=topk, dim=1)

        A = torch.zeros_like(S)
        A.scatter_(1, idx, vals)

        if add_self_loop:
            A.fill_diagonal_(1.0)

        A = A / (A.sum(dim=1, keepdim=True) + 1e-12)
        return A

    def _get_relfg_graph(self):
        """
        Build per-batch refined relation graph with gradients flowing only to relfg_gnn.
        centers are detached so we don't backprop through stored buffers.
        """
        C = self.centers.detach()
        A = self._build_adj_topk(C, topk=self.relfg_topk, add_self_loop=True)
        C_refined = self.relfg_gnn(C, A)  # gradients to GNN params only
        G = self._cosine_graph(C_refined)
        return G

    # -------------------------
    # Forward
    # -------------------------
    def forward(self, xf: torch.Tensor, target: torch.Tensor, epoch: int) -> torch.Tensor:
        """
        xf: (B, d)
        target: (B,)
        epoch: 0-based epoch index
        """
        target = target.view(-1).long()

        # accumulate centers (no grad)
        if self.training:
            with torch.no_grad():
                self.sum_feats.index_add_(0, target, xf.detach())
                self.counts.index_add_(0, target, xf.new_ones((target.numel(), 1)))

        # warmup phase
        if epoch < self.start_relfg:
            return xf.new_tensor(0.0)

        # -------- center loss (OCL) --------
        if self.ocl:
            centers_batch = self.centers[target]
            center_loss = (xf - centers_batch).pow(2).sum(dim=-1).mean() * self.weight_cent
        else:
            center_loss = xf.new_tensor(0.0)

        # -------- relation loss (graph) --------
        if self.graph:
            xf_norm = self._normalize(xf)
            centers_norm = self._normalize(self.centers)
            sample_to_class = xf_norm @ centers_norm.t()  # (B,K)

            if self.use_relfg and (self.relfg_gnn is not None):
                class_graph = self._get_relfg_graph()          # (K,K)
                target_rows = class_graph[target]              # (B,K)
            else:
                target_rows = self.baseline_graph[target]      # (B,K), detached

            if self.distmethod == "eu":
                P = _safe_exp(target_rows / self.tau)
                Q = _safe_exp(sample_to_class / self.tau)
                rel_loss = (P - Q).pow(2).sum(dim=-1).mean() * self.eta

            elif self.distmethod == "kl":
                P = F.softmax(target_rows / self.tau, dim=-1)
                Q = F.softmax(sample_to_class / self.tau, dim=-1)
                rel_loss = F.kl_div(Q.log(), P, reduction="none").sum(dim=-1).mean() * self.eta

            else:
                raise ValueError(f"Unknown distmethod: {self.distmethod}")

        else:
            rel_loss = xf.new_tensor(0.0)

        return center_loss + rel_loss

    # -------------------------
    # Update centers + cache baseline graph
    # -------------------------
    def update(self):
        """
        Call once per epoch after training to update class centers.
        Baseline graph is cached detached.
        """
        with torch.no_grad():
            idx = torch.where(self.counts.squeeze(1) > 0)[0]
            if idx.numel() > 0:
                self.centers[idx] = (self.sum_feats[idx] / self.counts[idx])

            self.baseline_graph = self._cosine_graph(self.centers).detach()

            self.sum_feats.zero_()
            self.counts.zero_()


class RELFG_AUG(nn.Module):
    """
    RELFG loss module for SnapMix/MixUp/CutMix training path.
    """

    def __init__(self, conf, feat_dim: int, use_gpu: bool = False):
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.num_classes = int(conf.num_class)

        self.start_relfg = getattr(conf, "start_relfg", getattr(conf, "start_dtrg", 1))

        self.ocl = bool(conf.ocl)
        self.weight_cent = float(conf.weight_cent)
        self.graph = bool(conf.graph)
        self.distmethod = str(conf.distmethod)
        self.tau = float(conf.tau)
        self.eta = float(conf.eta)

        self.review_mix_center = bool(getattr(conf, "review_mix_center", False))

        self.use_relfg = bool(getattr(conf, "use_relfg", False))
        self.relfg_topk = int(getattr(conf, "relfg_topk", 10))
        self.relfg_layers = int(getattr(conf, "relfg_layers", 2))
        self.relfg_dropout = float(getattr(conf, "relfg_dropout", 0.1))
        self.relfg_hidden = int(getattr(conf, "relfg_hidden", 0))

        self.register_buffer("centers", torch.randn(self.num_classes, self.feat_dim))
        self.register_buffer("sum_feats", torch.zeros(self.num_classes, self.feat_dim))
        self.register_buffer("counts", torch.zeros(self.num_classes, 1))

        self.relfg_gnn = None
        if self.use_relfg:
            if RELFG_GCN is None:
                raise ImportError(
                    "RELFG_GCN not found. Create networks/relfg_gnn.py and define RELFG_GCN."
                )
            self.relfg_gnn = RELFG_GCN(
                d=self.feat_dim,
                hidden=self.relfg_hidden,
                layers=self.relfg_layers,
                dropout=self.relfg_dropout,
            )

        self.register_buffer("baseline_graph", self._cosine_graph(self.centers).detach())

        if use_gpu:
            self.cuda()

    def _normalize(self, X, eps=1e-12):
        return X / (X.norm(dim=1, keepdim=True) + eps)

    def _cosine_graph(self, C):
        Cn = self._normalize(C)
        return Cn @ Cn.t()

    def _build_adj_topk(self, C, topk=10, add_self_loop=True):
        S = torch.clamp(self._cosine_graph(C), min=0.0)
        K = S.size(0)
        topk = max(1, min(int(topk), K))
        vals, idx = torch.topk(S, k=topk, dim=1)
        A = torch.zeros_like(S)
        A.scatter_(1, idx, vals)
        if add_self_loop:
            A.fill_diagonal_(1.0)
        A = A / (A.sum(dim=1, keepdim=True) + 1e-12)
        return A

    def _get_relfg_graph(self):
        C = self.centers.detach()
        A = self._build_adj_topk(C, topk=self.relfg_topk, add_self_loop=True)
        C_refined = self.relfg_gnn(C, A)
        return self._cosine_graph(C_refined)

    def forward(
        self,
        xf: torch.Tensor,
        target_a: torch.Tensor,
        target_b: torch.Tensor,
        lam_a: torch.Tensor,
        lam_b: torch.Tensor,
        epoch: int,
    ) -> torch.Tensor:
        target_a = target_a.view(-1).long()
        target_b = target_b.view(-1).long()

        if self.training:
            with torch.no_grad():
                self.sum_feats.index_add_(0, target_a, lam_a.unsqueeze(1) * xf.detach())
                self.sum_feats.index_add_(0, target_b, lam_b.unsqueeze(1) * xf.detach())
                self.counts.index_add_(0, target_a, lam_a.unsqueeze(1))
                self.counts.index_add_(0, target_b, lam_b.unsqueeze(1))

        if epoch < self.start_relfg:
            return xf.new_tensor(0.0)

        # center loss
        if self.ocl:
            ca = self.centers[target_a]
            cb = self.centers[target_b]
            if self.review_mix_center:
                mix_center = lam_a.unsqueeze(-1) * ca + lam_b.unsqueeze(-1) * cb
                cent_loss = (xf - mix_center).pow(2).sum(dim=-1).mean()
            else:
                cent_loss = (lam_a * (xf - ca).pow(2).sum(dim=-1)).mean() + \
                            (lam_b * (xf - cb).pow(2).sum(dim=-1)).mean()
            cent_loss = cent_loss * self.weight_cent
        else:
            cent_loss = xf.new_tensor(0.0)

        # relation loss
        if self.graph:
            xf_norm = self._normalize(xf)
            centers_norm = self._normalize(self.centers)
            sample_to_class = xf_norm @ centers_norm.t()

            if self.use_relfg and (self.relfg_gnn is not None):
                G = self._get_relfg_graph()
                Sa = G[target_a]
                Sb = G[target_b]
            else:
                Sa = self.baseline_graph[target_a]
                Sb = self.baseline_graph[target_b]

            if self.distmethod == "eu":
                Pa = _safe_exp(Sa / self.tau)
                Pb = _safe_exp(Sb / self.tau)
                Q = _safe_exp(sample_to_class / self.tau)

                da = (Pa - Q).pow(2).sum(dim=-1)
                db = (Pb - Q).pow(2).sum(dim=-1)
                rel_loss = (lam_a * da).mean() + (lam_b * db).mean()
                rel_loss = rel_loss * self.eta

            elif self.distmethod == "kl":
                Pa = F.softmax(Sa / self.tau, dim=-1)
                Pb = F.softmax(Sb / self.tau, dim=-1)
                Q = F.softmax(sample_to_class / self.tau, dim=-1)

                kLa = F.kl_div(Q.log(), Pa, reduction="none").sum(dim=-1)
                kLb = F.kl_div(Q.log(), Pb, reduction="none").sum(dim=-1)
                rel_loss = (lam_a * kLa).mean() + (lam_b * kLb).mean()
                rel_loss = rel_loss * self.eta

            else:
                raise ValueError(f"Unknown distmethod: {self.distmethod}")

        else:
            rel_loss = xf.new_tensor(0.0)

        return cent_loss + rel_loss

    def update(self):
        with torch.no_grad():
            idx = torch.where(self.counts.squeeze(1) > 0)[0]
            if idx.numel() > 0:
                self.centers[idx] = (self.sum_feats[idx] / self.counts[idx])

            self.baseline_graph = self._cosine_graph(self.centers).detach()

            self.sum_feats.zero_()
            self.counts.zero_()
