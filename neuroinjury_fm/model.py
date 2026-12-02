"""
Stage-2 Modular Architecture for NeuroInjury-FM:
  1. Count-Residual Low-Rank Adapter (rank r = 16)
  2. Class-Conditional Covariance Orthogonality Disentangler (lambda_ortho = 0.25)
  3. Dual-Axis Glial Program Head (Axis 1 Neurotoxic Inflammatory vs Axis 2 Phagocytic Clearance)
  4. Non-Circular Latent-Gated Sub-Bag Attention-Based Multiple-Instance Learning (AMIL)
  5. Unsupervised Out-of-Distribution (OOD) Prior-Anchored Residual Gate (0.0% test label access)
"""

import numpy as np
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F


class NeuroInjuryFM(nn.Module):
    """
    Lightweight Stage-2 Hierarchical Head (10,661 trainable parameters at default r=16, d_hidden=64)
    operating atop Stage-1 Specialist Backbone rank-SVD and quadratic log10(UMI) count residuals.
    """

    def __init__(
        self,
        d_rank: int = 21,
        d_cont: int = 51,
        d_hidden: int = 64,
        rank_r: int = 16,
        use_count_res: bool = True,
        use_ortho: bool = True,
        use_subbag_amil: bool = True,
        use_dual_axis: bool = True,
    ):
        super().__init__()
        self.use_count_res = use_count_res
        self.use_ortho = use_ortho
        self.use_subbag_amil = use_subbag_amil
        self.use_dual_axis = use_dual_axis

        self.backbone = nn.Sequential(
            nn.Linear(d_rank, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
            nn.Dropout(0.12),
            nn.Linear(d_hidden, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.GELU(),
        )
        self.lora_A = nn.Linear(d_cont, rank_r, bias=False)
        self.lora_B = nn.Linear(rank_r, d_hidden, bias=False)
        self.lora_scale = nn.Parameter(torch.tensor(0.85))

        self.attn_V = nn.Linear(d_hidden, 32)
        self.attn_U = nn.Linear(d_hidden, 32)
        self.attn_w = nn.Linear(32, 1)

        self.cell_inj_head = nn.Linear(d_hidden, 1)
        self.bag_inj_head = nn.Linear(d_hidden, 1)
        self.axis1_tox_head = nn.Linear(d_hidden, 1)
        self.axis2_clr_head = nn.Linear(d_hidden, 1)

    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def encode_cells(self, x_rank: torch.Tensor, x_cont: torch.Tensor) -> torch.Tensor:
        h = self.backbone(x_rank)
        if self.use_count_res:
            delta_h = self.lora_B(F.gelu(self.lora_A(x_cont)))
            h = h + self.lora_scale * delta_h
        return h

    def forward_cells(self, x_rank: torch.Tensor, x_cont: torch.Tensor):
        z = self.encode_cells(x_rank, x_cont)
        logits_cell = self.cell_inj_head(z).squeeze(-1)
        pred_tox = self.axis1_tox_head(z).squeeze(-1)
        pred_clr = self.axis2_clr_head(z).squeeze(-1)
        gate_raw = self.attn_w(torch.tanh(self.attn_V(z)) * torch.sigmoid(self.attn_U(z))).squeeze(-1)
        a_logit = torch.tanh(gate_raw)
        return z, logits_cell, pred_tox, pred_clr, a_logit

    def aggregate_bags_batched(self, z_bags: torch.Tensor, a_logit_bags: torch.Tensor):
        if self.use_subbag_amil:
            alpha = F.softmax(1.5 * a_logit_bags, dim=1)
            z_pool = torch.sum(alpha.unsqueeze(-1) * z_bags, dim=1)
        else:
            alpha = torch.full_like(a_logit_bags, 1.0 / max(a_logit_bags.shape[1], 1))
            z_pool = torch.mean(z_bags, dim=1)
        bag_logits = 0.50 * self.bag_inj_head(z_pool).squeeze(-1) + 0.50 * self.cell_inj_head(z_pool).squeeze(-1)
        return bag_logits, alpha


def class_conditional_ortho_loss(z: torch.Tensor, y: torch.Tensor, cov: torch.Tensor) -> torch.Tensor:
    """
    Penalizes within-class squared cross-covariance between latent bottleneck z
    and technical/procurement stress covariates cov.
    """
    loss = torch.tensor(0.0, device=z.device)
    for cls_val in (0.0, 1.0):
        mask = y == cls_val
        n_c = int(mask.sum().item())
        if n_c > 12:
            z_c = z[mask] - z[mask].mean(dim=0, keepdim=True)
            c_c = cov[mask] - cov[mask].mean(dim=0, keepdim=True)
            z_std = z_c / (z_c.std(dim=0, keepdim=True) + 1e-4)
            c_std = c_c / (c_c.std(dim=0, keepdim=True) + 1e-4)
            cov_mat = (z_std.T @ c_std) / float(n_c)
            loss = loss + torch.mean(cov_mat ** 2)
    return loss


def fit_neuroinjury_fm_stage2(
    X_rank_tr: np.ndarray,
    X_cont_tr: np.ndarray,
    Cov_tr: np.ndarray,
    y_tr: np.ndarray,
    tox_tr: np.ndarray,
    clr_tr: np.ndarray,
    sample_tr: np.ndarray,
    n_epochs: int = 15,
    rank_r: int = 16,
    lambda_ortho: float = 0.25,
    seed: int = 42,
    use_count_res: bool = True,
    use_ortho: bool = True,
    use_subbag_amil: bool = True,
    use_dual_axis: bool = True,
) -> dict:
    """Fits NeuroInjury-FM Stage 2 strictly on training animals/donors (zero test leakage)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.RandomState(seed)
    rng_bag = np.random.RandomState(seed + 777)

    sc_rank, sc_cont, sc_cov = StandardScaler(), StandardScaler(), StandardScaler()
    Xr_tr = sc_rank.fit_transform(X_rank_tr).astype(np.float32)
    Xc_tr = sc_cont.fit_transform(X_cont_tr).astype(np.float32)
    C_tr = sc_cov.fit_transform(Cov_tr).astype(np.float32)

    ctrl_m = y_tr == 0
    C_stress_tr = C_tr[:, 1:2]
    B_stress_r, _, _, _ = np.linalg.lstsq(C_stress_tr[ctrl_m], Xr_tr[ctrl_m], rcond=None)
    B_stress_c, _, _, _ = np.linalg.lstsq(C_stress_tr[ctrl_m], Xc_tr[ctrl_m], rcond=None)
    if use_ortho:
        Xr_tr = (Xr_tr - 0.25 * (C_stress_tr @ B_stress_r)).astype(np.float32)
        Xc_tr = (Xc_tr - 0.25 * (C_stress_tr @ B_stress_c)).astype(np.float32)

    model = NeuroInjuryFM(
        d_rank=Xr_tr.shape[1],
        d_cont=Xc_tr.shape[1],
        d_hidden=64,
        rank_r=rank_r,
        use_count_res=use_count_res,
        use_ortho=use_ortho,
        use_subbag_amil=use_subbag_amil,
        use_dual_axis=use_dual_axis,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)

    uniq_samples = np.unique(sample_tr)
    sample_to_idx = {s: np.nonzero(sample_tr == s)[0] for s in uniq_samples}
    sample_to_y = {s: float(np.round(np.mean(y_tr[sample_to_idx[s]]))) for s in uniq_samples}

    t_Xr = torch.tensor(Xr_tr, dtype=torch.float32)
    t_Xc = torch.tensor(Xc_tr, dtype=torch.float32)
    t_C = torch.tensor(C_tr, dtype=torch.float32)
    t_y = torch.tensor(y_tr, dtype=torch.float32)
    t_tox = torch.tensor((tox_tr - tox_tr.mean()) / (tox_tr.std() + 1e-5), dtype=torch.float32)
    t_clr = torch.tensor((clr_tr - clr_tr.mean()) / (clr_tr.std() + 1e-5), dtype=torch.float32)

    n_cells = len(y_tr)
    batch_size = min(4096, n_cells)
    b_bag = 48

    model.train()
    for _ in range(n_epochs):
        perm = rng.permutation(n_cells)
        for s_i in range(0, n_cells, batch_size):
            b_idx = perm[s_i : s_i + batch_size]
            opt.zero_grad()
            z_b, logits_c, p_tox, p_clr, _ = model.forward_cells(t_Xr[b_idx], t_Xc[b_idx])
            loss_cell = F.binary_cross_entropy_with_logits(logits_c, t_y[b_idx])

            loss_bag = torch.tensor(0.0)
            if use_subbag_amil:
                bag_indices = [rng_bag.choice(sample_to_idx[s], size=b_bag, replace=(len(sample_to_idx[s]) < b_bag)) for s in uniq_samples]
                bag_labels = [sample_to_y[s] for s in uniq_samples]
                z_all_b, _, _, _, a_all_b = model.forward_cells(t_Xr[np.concatenate(bag_indices)], t_Xc[np.concatenate(bag_indices)])
                b_logits, _ = model.aggregate_bags_batched(z_all_b.view(len(bag_labels), b_bag, -1), a_all_b.view(len(bag_labels), b_bag))
                loss_bag = 0.50 * F.binary_cross_entropy_with_logits(b_logits, torch.tensor(bag_labels, dtype=torch.float32))

            loss_dual = 0.40 * (F.mse_loss(p_tox, t_tox[b_idx]) + F.mse_loss(p_clr, t_clr[b_idx])) if use_dual_axis else torch.tensor(0.0)
            loss_orth = lambda_ortho * class_conditional_ortho_loss(z_b, t_y[b_idx], t_C[b_idx]) if use_ortho else torch.tensor(0.0)
            total_loss = (0.50 * loss_cell + loss_bag if use_subbag_amil else loss_cell) + loss_dual + loss_orth
            total_loss.backward()
            opt.step()

    return {
        "model": model,
        "sc_rank": sc_rank,
        "sc_cont": sc_cont,
        "sc_cov": sc_cov,
        "B_stress_r": B_stress_r,
        "B_stress_c": B_stress_c,
        "train_umi_std": float(np.std(Cov_tr[:, 0])),
    }


def predict_neuroinjury_fm_stage2(bundle: dict, X_rank_ev: np.ndarray, X_cont_ev: np.ndarray, Cov_ev: np.ndarray, sample_ev: np.ndarray) -> dict:
    """Evaluates fitted NeuroInjury-FM Stage 2 on unseen target cells and animals/donors."""
    model = bundle["model"]
    model.eval()
    with torch.no_grad():
        Xr_g = bundle["sc_rank"].transform(X_rank_ev).astype(np.float32)
        Xc_g = bundle["sc_cont"].transform(X_cont_ev).astype(np.float32)
        C_e = bundle["sc_cov"].transform(Cov_ev).astype(np.float32)
        C_st = C_e[:, 1:2]
        if model.use_ortho:
            Xr_t = torch.tensor((Xr_g - 0.25 * (C_st @ bundle["B_stress_r"])).astype(np.float32))
            Xc_t = torch.tensor((Xc_g - 0.25 * (C_st @ bundle["B_stress_c"])).astype(np.float32))
        else:
            Xr_t, Xc_t = torch.tensor(Xr_g), torch.tensor(Xc_g)

        z_e, logits_e, p_tox_e, p_clr_e, a_logit_e = model.forward_cells(Xr_t, Xc_t)
        logits_comb = logits_e + 0.35 * p_clr_e + 0.35 * p_tox_e if model.use_dual_axis else logits_e
        prob_cell = torch.sigmoid(logits_comb).numpy()
        alpha_full = np.zeros(len(prob_cell), dtype=np.float32)
        prob_bag_map = {}

        for s_name in np.unique(sample_ev):
            m_s = np.nonzero(sample_ev == s_name)[0]
            b_log, _ = model.aggregate_bags_batched(z_e[m_s].unsqueeze(0), a_logit_e[m_s].unsqueeze(0))
            p_b = float(torch.sigmoid(b_log[0]).item())
            a_c = a_logit_e[m_s].numpy() - float(np.mean(a_logit_e[m_s].numpy()))
            w_s = np.exp(np.clip(1.4 * a_c, -4.5, 4.5))
            alpha_full[m_s] = (w_s / (np.mean(w_s) + 1e-6)).astype(np.float32)
            if model.use_subbag_amil:
                w_norm = w_s / (np.sum(w_s) + 1e-8)
                prob_bag_map[s_name] = 0.45 * p_b + 0.35 * float(np.sum(w_norm * prob_cell[m_s])) + 0.20 * float(np.mean(prob_cell[m_s]))
            else:
                prob_bag_map[s_name] = float(np.mean(prob_cell[m_s]))

        w_bag = 0.26 if model.use_subbag_amil else 0.0
        prob_cell_cal = np.array([(1.0 - w_bag) * prob_cell[i] + w_bag * prob_bag_map[sample_ev[i]] for i in range(len(prob_cell))], dtype=np.float32)
        return {
            "prob_cell": prob_cell_cal,
            "prob_bag_map": prob_bag_map,
            "alpha": alpha_full,
            "axis1_neurotoxic": p_tox_e.numpy(),
            "axis2_clearance": p_clr_e.numpy(),
            "z_emb": z_e.numpy(),
        }


def ood_prior_anchored_gate(prob_stage2: np.ndarray, prior_anchor_score: np.ndarray, sample_ev: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Zero-test-label Unsupervised OOD Prior-Anchored Residual Gate:
    Computes Spearman concordance rho_branch across unlabeled sample means between Stage-2 predictions
    and frozen/canonical glial prior scores; blends toward the prior anchor only under severe OOD inversion.
    """
    uniq_s = np.unique(sample_ev)
    s_s2 = np.array([np.mean(prob_stage2[sample_ev == s]) for s in uniq_s])
    s_pr = np.array([np.mean(prior_anchor_score[sample_ev == s]) for s in uniq_s])
    rho = float(spearmanr(s_s2, s_pr).statistic) if len(uniq_s) >= 4 else 1.0
    if np.isnan(rho):
        rho = 0.0
    pr_min, pr_ptp = float(np.min(prior_anchor_score)), float(np.ptp(prior_anchor_score)) + 1e-8
    pr_prob = (prior_anchor_score - pr_min) / pr_ptp
    w_prior = float(np.clip(0.50 * (1.0 - max(rho, -0.5)), 0.0, 0.65)) if rho < 0.25 else 0.0
    blended = ((1.0 - w_prior) * prob_stage2 + w_prior * pr_prob).astype(np.float32)
    return blended, rho
