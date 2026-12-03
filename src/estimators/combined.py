"""
Combined Early-Stage Computational Depth Estimators (strictly Depth-2 Information Boundary).

Implements four complementary combination strategies:
  1. MultiScalarFusionEstimator: Combines [Confidence, Entropy, Margin] (3D scalar fusion).
  2. HybridFeatureScalarMLP: Fuses 192D [CLS] token + 100D early logits + 10D uncertainty summary.
  3. StackedMetaEnsembleEstimator: Validation-fitted meta-combiner over diverse Depth-2 estimators.
  4. SafetyConservativeEnsembleEstimator: Risk-averse max-depth consensus (Max[Hybrid-MLP, Margin]).
"""

from typing import List, Optional, Tuple
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

try:
    from src.estimators.base import BaseEstimator
except ImportError:
    from .base import BaseEstimator


def build_hybrid_depth2_features(
    cls_tokens: np.ndarray,
    early_logits: np.ndarray,
    early_conf: np.ndarray,
    early_entropy: np.ndarray,
    early_margin: np.ndarray,
) -> np.ndarray:
    """
    Construct the 302D strictly Depth-2 hybrid feature matrix combining:
      - 192D intermediate [CLS] token
      - 100D Depth-2 classification logits
      - 10D Depth-2 uncertainty & norm summary
    """
    cls_arr = np.asarray(cls_tokens, dtype=np.float32)
    logits_arr = np.asarray(early_logits, dtype=np.float32)

    # Stable softmax probabilities from Depth-2 logits
    shifted = logits_arr - np.max(logits_arr, axis=1, keepdims=True)
    exp_l = np.exp(shifted)
    probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)

    sorted_probs = np.sort(probs, axis=1)
    top2_prob = sorted_probs[:, -2]
    top5_prob_sum = np.sum(sorted_probs[:, -5:], axis=1)

    sorted_logits = np.sort(logits_arr, axis=1)
    logit_max = sorted_logits[:, -1]
    logit_margin = sorted_logits[:, -1] - sorted_logits[:, -2]
    logit_energy = logsumexp(logits_arr, axis=1).astype(np.float32)

    cls_norm = np.linalg.norm(cls_arr, axis=1)
    logit_norm = np.linalg.norm(logits_arr, axis=1)

    uncertainty_block = np.column_stack([
        np.asarray(early_conf, dtype=np.float32),
        np.asarray(early_entropy, dtype=np.float32),
        np.asarray(early_margin, dtype=np.float32),
        top2_prob.astype(np.float32),
        top5_prob_sum.astype(np.float32),
        logit_max.astype(np.float32),
        logit_margin.astype(np.float32),
        logit_energy.astype(np.float32),
        cls_norm.astype(np.float32),
        logit_norm.astype(np.float32),
    ])
    return np.hstack([cls_arr, logits_arr, uncertainty_block]).astype(np.float32)


class MultiScalarFusionEstimator(BaseEstimator):
    """
    Combined Estimator 1: Combines the 3 Depth-2 scalar estimators
    [early_confidence, early_entropy, early_margin] via Gradient Boosted Trees.
    """

    def __init__(self, allowed_depths: Optional[List[int]] = None, seed: int = 42):
        super().__init__(name="Multi-Scalar Fusion (Conf+Ent+Margin)", allowed_depths=allowed_depths)
        self.seed = seed
        self.scaler = StandardScaler()
        self.model = HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=4,
            learning_rate=0.05,
            min_samples_leaf=30,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=15,
            random_state=seed,
        )

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        val_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> "MultiScalarFusionEstimator":
        X_scaled = self.scaler.fit_transform(np.asarray(X_train, dtype=np.float32))
        y = np.asarray(y_train, dtype=int)
        self.model.fit(X_scaled, y)
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.is_fitted, "Estimator must be fitted before predict"
        X_scaled = self.scaler.transform(np.asarray(X, dtype=np.float32))
        return self.model.predict(X_scaled).astype(int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.is_fitted, "Estimator must be fitted before predict_proba"
        X_scaled = self.scaler.transform(np.asarray(X, dtype=np.float32))
        raw_probs = self.model.predict_proba(X_scaled)
        aligned = np.zeros((len(X), len(self.allowed_depths)), dtype=np.float64)
        depth_to_idx = {d: i for i, d in enumerate(self.allowed_depths)}
        for col_idx, cls_val in enumerate(self.model.classes_):
            if int(cls_val) in depth_to_idx:
                aligned[:, depth_to_idx[int(cls_val)]] = raw_probs[:, col_idx]
        return aligned


class _HybridRouterNet(nn.Module):
    def __init__(self, in_dim: int, num_classes: int):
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
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HybridFeatureScalarMLP(BaseEstimator):
    """
    Combined Estimator 2: Fuses 192D [CLS] + 100D early logits + 10D uncertainty summary (302D)
    strictly extracted at Depth 2 into a regularized 2-layer neural router.
    """

    def __init__(
        self,
        allowed_depths: Optional[List[int]] = None,
        in_dim: int = 302,
        epochs: int = 60,
        lr: float = 1e-3,
        weight_decay: float = 2e-2,
        batch_size: int = 128,
        seed: int = 42,
        device: Optional[torch.device] = None,
    ):
        super().__init__(name="Hybrid Feature+Uncertainty MLP", allowed_depths=allowed_depths)
        self.in_dim = in_dim
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.seed = seed
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.scaler = StandardScaler()
        self.depth_to_idx = {d: i for i, d in enumerate(self.allowed_depths)}
        self.idx_to_depth = {i: d for i, d in enumerate(self.allowed_depths)}
        torch.manual_seed(seed)
        self.model = _HybridRouterNet(in_dim=in_dim, num_classes=len(self.allowed_depths)).to(self.device)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        val_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> "HybridFeatureScalarMLP":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        X_tr_scaled = self.scaler.fit_transform(np.asarray(X_train, dtype=np.float32))
        y_tr = np.array([self.depth_to_idx[int(y)] for y in y_train], dtype=np.int64)

        train_loader = DataLoader(
            TensorDataset(torch.tensor(X_tr_scaled, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.long)),
            batch_size=self.batch_size,
            shuffle=True,
        )

        has_val = val_data is not None
        if has_val:
            X_v_scaled = self.scaler.transform(np.asarray(val_data[0], dtype=np.float32))
            y_v = np.array([self.depth_to_idx[int(y)] for y in val_data[1]], dtype=np.int64)
            X_val_t = torch.tensor(X_v_scaled, dtype=torch.float32).to(self.device)
            y_val_t = torch.tensor(y_v, dtype=torch.long).to(self.device)

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs, eta_min=1e-5)

        best_val_loss = float("inf")
        best_state_dict = None

        for _ in range(self.epochs):
            self.model.train()
            for bx, by in train_loader:
                bx, by = bx.to(self.device), by.to(self.device)
                optimizer.zero_grad()
                loss = criterion(self.model(bx), by)
                loss.backward()
                optimizer.step()
            scheduler.step()

            if has_val:
                self.model.eval()
                with torch.no_grad():
                    val_loss = criterion(self.model(X_val_t), y_val_t).item()
                if val_loss < best_val_loss or best_state_dict is None:
                    best_val_loss = val_loss
                    best_state_dict = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                best_state_dict = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}

        if best_state_dict is not None:
            self.model.load_state_dict(best_state_dict)

        self.is_fitted = True
        return self

    @torch.no_grad()
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.is_fitted, "Estimator must be fitted before predict_proba"
        self.model.eval()
        X_scaled = self.scaler.transform(np.asarray(X, dtype=np.float32))
        logits = self.model(torch.tensor(X_scaled, dtype=torch.float32).to(self.device))
        return torch.softmax(logits, dim=-1).cpu().numpy()

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        pred_indices = probs.argmax(axis=-1)
        return np.array([self.idx_to_depth[int(i)] for i in pred_indices], dtype=int)


class StackedMetaEnsembleEstimator(BaseEstimator):
    """
    Combined Estimator 3: Validation-fitted meta-ensemble combining predicted class
    probabilities from diverse Depth-2 estimators (Feature LogReg + Multi-Scalar Fusion
    + Learned MLP + Hybrid MLP). Selects simplex soft-voting vs regularized log-prob
    meta-logistic strictly via 5-fold CV inside the Validation split (zero Test leakage).
    """

    def __init__(self, allowed_depths: Optional[List[int]] = None, seed: int = 42):
        super().__init__(name="Stacked Meta-Ensemble", allowed_depths=allowed_depths)
        self.seed = seed
        self.depth_to_idx = {d: i for i, d in enumerate(self.allowed_depths)}
        self.idx_to_depth = {i: d for i, d in enumerate(self.allowed_depths)}
        self.chosen_strategy: str = "simplex_soft_vote"
        self.weights: Optional[np.ndarray] = None
        self.meta_lr: Optional[LogisticRegression] = None
        self.cv_summary: dict = {}

    @staticmethod
    def _fit_simplex_weights(prob_list: List[np.ndarray], y_idx: np.ndarray) -> np.ndarray:
        m = len(prob_list)
        eps = 1e-7

        def nll(w):
            p_blend = sum(w[i] * prob_list[i] for i in range(m))
            p_true = np.clip(p_blend[np.arange(len(y_idx)), y_idx], eps, 1.0)
            return float(-np.mean(np.log(p_true)))

        init_w = np.full(m, 1.0 / m)
        bounds = [(0.0, 1.0)] * m
        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
        res = minimize(nll, init_w, method="SLSQP", bounds=bounds, constraints=constraints)
        w_opt = np.clip(res.x, 0.0, 1.0)
        return w_opt / np.sum(w_opt)

    @staticmethod
    def _log_prob_features(prob_list: List[np.ndarray]) -> np.ndarray:
        return np.hstack([np.log(np.clip(p, 1e-6, 1.0)) for p in prob_list])

    def fit(
        self,
        X_train: List[np.ndarray],
        y_train: np.ndarray,
        val_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> "StackedMetaEnsembleEstimator":
        """
        X_train here is the list of Validation-split probability matrices [P_1, ..., P_M]
        and y_train is y_val (strictly disjoint from Test split).
        """
        prob_list = [np.asarray(p, dtype=np.float64) for p in X_train]
        y = np.asarray(y_train, dtype=int)
        y_idx = np.array([self.depth_to_idx[int(d)] for d in y], dtype=int)

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.seed)
        simplex_accs, simplex_nlls = [], []
        metalr_accs, metalr_nlls = [], []
        X_logp = self._log_prob_features(prob_list)

        for tr_i, va_i in skf.split(X_logp, y_idx):
            tr_probs = [p[tr_i] for p in prob_list]
            va_probs = [p[va_i] for p in prob_list]

            # Strategy A: Convex Simplex Soft-Voting
            w = self._fit_simplex_weights(tr_probs, y_idx[tr_i])
            p_va_s = sum(w[k] * va_probs[k] for k in range(len(prob_list)))
            simplex_accs.append(np.mean(p_va_s.argmax(axis=1) == y_idx[va_i]))
            simplex_nlls.append(-np.mean(np.log(np.clip(p_va_s[np.arange(len(va_i)), y_idx[va_i]], 1e-7, 1.0))))

            # Strategy B: Regularized Meta-Logistic on Log-Probabilities
            lr = LogisticRegression(C=0.5, max_iter=1000, solver="lbfgs", random_state=self.seed)
            lr.fit(X_logp[tr_i], y_idx[tr_i])
            p_va_lr = lr.predict_proba(X_logp[va_i])
            metalr_accs.append(np.mean(p_va_lr.argmax(axis=1) == y_idx[va_i]))
            metalr_nlls.append(-np.mean(np.log(np.clip(p_va_lr[np.arange(len(va_i)), y_idx[va_i]], 1e-7, 1.0))))

        s_acc, s_nll = float(np.mean(simplex_accs)), float(np.mean(simplex_nlls))
        m_acc, m_nll = float(np.mean(metalr_accs)), float(np.mean(metalr_nlls))
        self.cv_summary = {
            "simplex_cv_acc": round(s_acc * 100.0, 2),
            "simplex_cv_nll": round(s_nll, 4),
            "meta_lr_cv_acc": round(m_acc * 100.0, 2),
            "meta_lr_cv_nll": round(m_nll, 4),
        }

        if (m_acc > s_acc) or (np.isclose(m_acc, s_acc) and m_nll < s_nll):
            self.chosen_strategy = "meta_logistic_logprob"
            self.meta_lr = LogisticRegression(C=0.5, max_iter=1000, solver="lbfgs", random_state=self.seed)
            self.meta_lr.fit(X_logp, y_idx)
        else:
            self.chosen_strategy = "simplex_soft_vote"
            self.weights = self._fit_simplex_weights(prob_list, y_idx)

        self.is_fitted = True
        return self

    def predict_proba(self, X: List[np.ndarray]) -> np.ndarray:
        assert self.is_fitted, "Estimator must be fitted before predict_proba"
        prob_list = [np.asarray(p, dtype=np.float64) for p in X]
        if self.chosen_strategy == "meta_logistic_logprob":
            return self.meta_lr.predict_proba(self._log_prob_features(prob_list))
        return sum(self.weights[k] * prob_list[k] for k in range(len(prob_list)))

    def predict(self, X: List[np.ndarray]) -> np.ndarray:
        probs = self.predict_proba(X)
        return np.array([self.idx_to_depth[int(i)] for i in probs.argmax(axis=1)], dtype=int)


class SafetyConservativeEnsembleEstimator(BaseEstimator):
    """
    Combined Estimator 4: Risk-averse consensus router taking the element-wise maximum
    of two complementary depth estimators (e.g., Hybrid Feature+Uncertainty MLP & Prediction Margin).
    """

    def __init__(self, allowed_depths: Optional[List[int]] = None):
        super().__init__(name="Safety-Conservative (Max[Hybrid, Margin])", allowed_depths=allowed_depths)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        val_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> "SafetyConservativeEnsembleEstimator":
        self.is_fitted = True
        return self

    def predict(self, X: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        assert self.is_fitted, "Estimator must be fitted before predict"
        preds_a, preds_b = X
        return np.maximum(np.asarray(preds_a, dtype=int), np.asarray(preds_b, dtype=int))
