"""
Learned MLP computational depth estimator.
Trains a compact neural network mapping early features (block 2 CLS token, dim=192)
to predicted required depth in {2, 4, 6, 8, 10}.
Trained strictly on the training split; validation split is used for early stopping and model selection.
"""

import os
from typing import Optional, Tuple, List
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

try:
    from src.estimators.base import BaseEstimator
except ImportError:
    from .base import BaseEstimator


class DepthMLP(nn.Module):
    """
    Compact MLP predicting required computational depth classes.
    """

    def __init__(
        self,
        in_dim: int = 192,
        hidden_dim1: int = 128,
        hidden_dim2: int = 64,
        num_classes: int = 5,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim1),
            nn.LayerNorm(hidden_dim1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim1, hidden_dim2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LearnedMLPEstimator(BaseEstimator):
    """
    Estimator 5: Neural network mapping early internal representation -> required depth.
    """

    def __init__(
        self,
        allowed_depths: Optional[List[int]] = None,
        in_dim: int = 192,
        epochs: int = 100,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        batch_size: int = 32,
        device: Optional[torch.device] = None,
    ):
        super().__init__(name="Learned MLP", allowed_depths=allowed_depths)
        self.in_dim = in_dim
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.depth_to_idx = {d: i for i, d in enumerate(self.allowed_depths)}
        self.idx_to_depth = {i: d for i, d in enumerate(self.allowed_depths)}
        
        self.model = DepthMLP(
            in_dim=self.in_dim,
            num_classes=len(self.allowed_depths),
            dropout=0.1,
        ).to(self.device)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        val_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> "LearnedMLPEstimator":
        """
        Train the MLP strictly on X_train, y_train.
        Use val_data strictly for checkpoint selection and early stopping.
        """
        X_tr = torch.tensor(X_train, dtype=torch.float32)
        y_tr = torch.tensor([self.depth_to_idx[int(y)] for y in y_train], dtype=torch.long)
        
        train_ds = TensorDataset(X_tr, y_tr)
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)
        
        has_val = val_data is not None
        if has_val:
            X_v, y_v = val_data
            X_val_t = torch.tensor(X_v, dtype=torch.float32).to(self.device)
            y_val_t = torch.tensor([self.depth_to_idx[int(y)] for y in y_v], dtype=torch.long).to(self.device)

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        
        best_val_loss = float("inf")
        best_state_dict = None

        for epoch in range(1, self.epochs + 1):
            self.model.train()
            for bx, by in train_loader:
                bx, by = bx.to(self.device), by.to(self.device)
                optimizer.zero_grad()
                out = self.model(bx)
                loss = criterion(out, by)
                loss.backward()
                optimizer.step()

            if has_val:
                self.model.eval()
                with torch.no_grad():
                    val_out = self.model(X_val_t)
                    val_loss = criterion(val_out, y_val_t).item()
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
    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.is_fitted, "Estimator must be fitted before predict"
        self.model.eval()
        X_t = torch.tensor(X, dtype=torch.float32).to(self.device)
        logits = self.model(X_t)
        pred_indices = logits.argmax(dim=-1).cpu().numpy()
        return np.array([self.idx_to_depth[i] for i in pred_indices], dtype=int)

    @torch.no_grad()
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return softmax probabilities aligned strictly to self.allowed_depths."""
        assert self.is_fitted, "Estimator must be fitted before predict_proba"
        self.model.eval()
        X_t = torch.tensor(X, dtype=torch.float32).to(self.device)
        logits = self.model(X_t)
        return torch.softmax(logits, dim=-1).cpu().numpy()

    def save(self, filepath: str) -> None:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "allowed_depths": self.allowed_depths,
            "in_dim": self.in_dim,
        }, filepath)

    def load(self, filepath: str) -> None:
        ckpt = torch.load(filepath, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.is_fitted = True
