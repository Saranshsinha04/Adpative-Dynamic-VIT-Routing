"""
Speculative Kinematic Depth Routing (SKDR) Components.

Implements:
  1. SurvivalDepthEstimator: Predicts the 6-point correctness survival curve
     S(d | x_2) = P(ViT correct at depth d | Depth-2 state) trained on ALL images
     (including full-model failures) with BCEWithLogitsLoss.
  2. DepthReliabilityCalibrator: Per-depth logistic calibrators mapping
     [top1_confidence, prediction_margin, entropy] -> calibrated correctness probability.
  3. SpeculativeDepthRouter: Upfront Depth-2 speculative depth jump with zero-waste
     course correction and validation-tuned accuracy-drop budgets.
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class _SurvivalNet(nn.Module):
    def __init__(self, in_dim: int, num_depths: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(128, num_depths),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SurvivalDepthEstimator:
    """
    Predicts correctness probability S(d | x_2) across all candidate depths simultaneously.
    Trained strictly on the Training split; best checkpoint selected on Validation BCE loss.
    """

    def __init__(
        self,
        allowed_depths: Optional[List[int]] = None,
        in_dim: int = 302,
        epochs: int = 45,
        lr: float = 1e-3,
        weight_decay: float = 2e-2,
        batch_size: int = 256,
        seed: int = 42,
        device: Optional[torch.device] = None,
    ):
        self.allowed_depths = sorted(allowed_depths if allowed_depths is not None else [2, 4, 6, 8, 10, 12])
        self.in_dim = in_dim
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.seed = seed
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.scaler = StandardScaler()
        torch.manual_seed(seed)
        self.model = _SurvivalNet(in_dim=in_dim, num_depths=len(self.allowed_depths)).to(self.device)
        self.is_fitted = False

    def analytical_router_mflops(self, num_classes: int = 100, embed_dim: int = 192) -> float:
        """Exact analytical MFLOPs (1 MAC = 2 FLOPs) of the Depth-2 router + Depth-2 head."""
        k = len(self.allowed_depths)
        mlp_flops = 2 * (self.in_dim * 256 + 256 * 128 + 128 * k)
        head_flops = 2 * embed_dim + 2 * embed_dim * num_classes
        return round((mlp_flops + head_flops) / 1e6, 4)

    def fit(
        self,
        X_train: np.ndarray,
        C_train: np.ndarray,
        val_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> "SurvivalDepthEstimator":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        X_tr_s = self.scaler.fit_transform(np.asarray(X_train, dtype=np.float32))
        C_tr = np.asarray(C_train, dtype=np.float32)

        loader = DataLoader(
            TensorDataset(torch.tensor(X_tr_s, dtype=torch.float32), torch.tensor(C_tr, dtype=torch.float32)),
            batch_size=self.batch_size,
            shuffle=True,
        )

        has_val = val_data is not None
        if has_val:
            X_va_s = self.scaler.transform(np.asarray(val_data[0], dtype=np.float32))
            X_va_t = torch.tensor(X_va_s, dtype=torch.float32).to(self.device)
            C_va_t = torch.tensor(np.asarray(val_data[1], dtype=np.float32), dtype=torch.float32).to(self.device)

        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs, eta_min=1e-5)

        best_val_loss = float("inf")
        best_sd = None

        for _ in range(self.epochs):
            self.model.train()
            for bx, bc in loader:
                bx, bc = bx.to(self.device), bc.to(self.device)
                optimizer.zero_grad()
                loss = criterion(self.model(bx), bc)
                loss.backward()
                optimizer.step()
            scheduler.step()

            if has_val:
                self.model.eval()
                with torch.no_grad():
                    vloss = criterion(self.model(X_va_t), C_va_t).item()
                if vloss < best_val_loss or best_sd is None:
                    best_val_loss = vloss
                    best_sd = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                best_sd = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}

        if best_sd is not None:
            self.model.load_state_dict(best_sd)
        self.is_fitted = True
        return self

    @torch.no_grad()
    def predict_survival(self, X: np.ndarray) -> np.ndarray:
        assert self.is_fitted, "SurvivalDepthEstimator must be fitted before predict_survival"
        self.model.eval()
        X_s = self.scaler.transform(np.asarray(X, dtype=np.float32))
        logits = self.model(torch.tensor(X_s, dtype=torch.float32).to(self.device))
        return torch.sigmoid(logits).cpu().numpy()

    def allocate_upfront(self, X: np.ndarray, tau: float) -> np.ndarray:
        """Return depth index j in {0..K-1} for earliest depth meeting survival threshold tau."""
        surv = self.predict_survival(X)
        k = len(self.allowed_depths)
        chosen = np.full(len(surv), k - 1, dtype=int)
        for j in range(k - 2, -1, -1):
            chosen[surv[:, j] >= tau] = j
        return chosen


class DepthReliabilityCalibrator:
    """
    Fits lightweight per-depth logistic reliability calibrators strictly on Train:
      [top1_confidence, prediction_margin, entropy] at depth d -> P(correct at d).
    """

    def __init__(self, allowed_depths: Optional[List[int]] = None, seed: int = 42):
        self.allowed_depths = sorted(allowed_depths if allowed_depths is not None else [2, 4, 6, 8, 10, 12])
        self.seed = seed
        self.scalers: List[StandardScaler] = []
        self.models: List[LogisticRegression] = []
        self.is_fitted = False

    def fit(
        self,
        conf_train: np.ndarray,
        marg_train: np.ndarray,
        entr_train: np.ndarray,
        corr_train: np.ndarray,
    ) -> "DepthReliabilityCalibrator":
        k = len(self.allowed_depths)
        self.scalers = []
        self.models = []
        for j in range(k - 1):
            Xj = np.column_stack([conf_train[:, j], marg_train[:, j], entr_train[:, j]]).astype(np.float32)
            sc = StandardScaler().fit(Xj)
            lr = LogisticRegression(C=1.0, max_iter=500, random_state=self.seed).fit(sc.transform(Xj), corr_train[:, j].astype(int))
            self.scalers.append(sc)
            self.models.append(lr)
        self.is_fitted = True
        return self

    def predict_reliability(
        self,
        conf_mat: np.ndarray,
        marg_mat: np.ndarray,
        entr_mat: np.ndarray,
    ) -> np.ndarray:
        assert self.is_fitted, "DepthReliabilityCalibrator must be fitted first"
        n = conf_mat.shape[0]
        k = len(self.allowed_depths)
        rel = np.ones((n, k), dtype=np.float64)
        for j in range(k - 1):
            Xj = np.column_stack([conf_mat[:, j], marg_mat[:, j], entr_mat[:, j]]).astype(np.float32)
            rel[:, j] = self.models[j].predict_proba(self.scalers[j].transform(Xj))[:, 1]
        return rel


class SpeculativeDepthRouter:
    """
    Speculative Depth Jump + Zero-Waste Course Correction Router (SKDR).

    1. At Depth 2, SurvivalDepthEstimator speculates target depth d1_idx where S(d1) >= tau.
    2. Jumps straight to d1_idx (zero intermediate exit heads evaluated between 2 and d1).
    3. At d1_idx, verifies calibrated reliability R(d1) >= gamma.
       - If satisfied (or d1 is final depth): exit immediately!
       - If failed (underestimation caught in real time): continue forwarding existing tokens
         (zero wasted block FLOPs) to d2_idx = max(d1_idx + 1, K - 2); if R(d2) < gamma, finish at K - 1.
    """

    def __init__(
        self,
        allowed_depths: List[int],
        flops_arr: np.ndarray,
        router_mflops: float = 0.26,
        head_mflops: float = 0.039,
    ):
        self.allowed_depths = list(allowed_depths)
        self.flops_arr = np.asarray(flops_arr, dtype=np.float64)
        self.router_mflops = float(router_mflops)
        self.head_mflops = float(head_mflops)

    def route(
        self,
        surv_probs: np.ndarray,
        rel_mat: np.ndarray,
        tau: float,
        gamma: float,
        fallback_mode: str = "penultimate",
    ) -> Dict[str, np.ndarray]:
        n, k = surv_probs.shape
        rows = np.arange(n)

        # Step 1: Upfront Depth-2 Speculative Jump
        d1_idx = np.full(n, k - 1, dtype=int)
        for j in range(k - 2, -1, -1):
            d1_idx[surv_probs[:, j] >= tau] = j

        # Step 2: 1-Bit Calibrated Speculative Check at d1_idx
        hit1 = (d1_idx == (k - 1)) | (rel_mat[rows, d1_idx] >= gamma)

        # Step 3: Zero-Waste Course Correction on Speculation Miss
        if fallback_mode == "adaptive_stride":
            d2_idx = np.where(hit1, d1_idx, np.minimum(d1_idx + 2, k - 1))
        elif fallback_mode == "next_step":
            d2_idx = np.where(hit1, d1_idx, np.minimum(d1_idx + 1, k - 1))
        else:
            d2_idx = np.where(hit1, d1_idx, np.minimum(np.maximum(d1_idx + 1, k - 2), k - 1))

        hit2 = hit1 | (d2_idx == (k - 1)) | (rel_mat[rows, d2_idx] >= gamma)
        final_idx = np.where(hit2, d2_idx, k - 1)

        # Exact honest FLOPs accounting (charge router + every rejected exit-head check)
        failed_checks = (~hit1).astype(np.int32) + ((~hit1) & (~hit2)).astype(np.int32)
        total_mflops = self.flops_arr[final_idx] + self.router_mflops + (self.head_mflops * failed_checks)

        return {
            "d1_idx": d1_idx,
            "final_idx": final_idx,
            "final_depths": np.array([self.allowed_depths[i] for i in final_idx], dtype=int),
            "hit1": hit1,
            "failed_checks": failed_checks,
            "total_mflops": total_mflops,
        }

    def tune_for_accuracy_budget(
        self,
        val_surv: np.ndarray,
        val_rel: np.ndarray,
        val_corr: np.ndarray,
        max_acc_drop_pct: float,
        fallback_modes: Optional[List[str]] = None,
    ) -> Tuple[float, float, Dict[str, float]]:
        """
        Grid-search (tau, gamma[, fallback_mode]) strictly on the Validation split to maximize
        real FLOPs saved subject to validation Top-1 accuracy drop <= max_acc_drop_pct relative
        to Full Depth-12.
        """
        n, k = val_corr.shape
        rows = np.arange(n)
        val_full_acc = float(np.mean(val_corr[:, k - 1]) * 100.0)
        full_mflops = float(self.flops_arr[k - 1])
        modes = fallback_modes if fallback_modes is not None else ["penultimate"]

        best_cfg = (0.95, 0.99)
        best_saved = -1e9
        best_val_stats = {"val_acc": val_full_acc, "val_drop": 0.0, "val_saved": 0.0, "fallback_mode": modes[0]}

        taus = np.linspace(0.40, 0.90, 21)
        gammas = np.linspace(0.60, 0.97, 38)

        for mode in modes:
            for tau in taus:
                for gamma in gammas:
                    out = self.route(val_surv, val_rel, float(tau), float(gamma), fallback_mode=mode)
                    acc = float(np.mean(val_corr[rows, out["final_idx"]]) * 100.0)
                    drop = val_full_acc - acc
                    saved = float((1.0 - np.mean(out["total_mflops"]) / full_mflops) * 100.0)
                    if drop <= max_acc_drop_pct and saved > best_saved:
                        best_saved = saved
                        best_cfg = (round(float(tau), 4), round(float(gamma), 4))
                        best_val_stats = {
                            "val_acc": round(acc, 2),
                            "val_drop": round(drop, 2),
                            "val_saved": round(saved, 2),
                            "fallback_mode": mode,
                        }

        return best_cfg[0], best_cfg[1], best_val_stats
