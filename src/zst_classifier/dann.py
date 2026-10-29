"""Domain-Adversarial Neural Network (DANN) for secular/domain-invariant
I/S/TTG classification of zircon chemistry.

Architecture (Ganin et al. 2016):
  * feature extractor  : MLP shared across domains
  * label head         : predicts I/S/TTG (supervised)
  * domain head        : predicts the source domain (e.g. era) via a
                         gradient-reversal layer, so the features become
                         domain-invariant.

Training alternates: minimise label loss, maximise domain loss (via GRL).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradientReversal(nn.Module):
    """Multiplies the gradient by -lambda during backprop (Ganin et al. 2016)."""

    def __init__(self, lambd: float = 1.0):
        super().__init__()
        self.lambd = lambd

    def forward(self, x):
        return _GradReverse.apply(x, self.lambd)


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


class DANN(nn.Module):
    """Feature extractor + label head + adversarial domain head."""

    def __init__(self, n_features: int, n_classes: int, n_domains: int,
                 hidden: int = 64, lambd: float = 1.0):
        super().__init__()
        self.lambd = lambd
        self.feature = nn.Sequential(
            nn.Linear(n_features, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.label_head = nn.Linear(hidden, n_classes)
        self.domain_head = nn.Sequential(
            GradientReversal(lambd),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_domains),
        )

    def forward(self, x):
        f = self.feature(x)
        return self.label_head(f), self.domain_head(f)


def train_dann(
    X_train, y_train, d_train, X_val, y_val, d_val,
    n_classes: int, n_domains: int,
    epochs: int = 200, lr: float = 1e-3, batch: int = 64,
    lambd: float = 1.0, random_state: int = 42,
    device: str = "cpu",
):
    """Train a DANN and return (model, val_label_acc, val_domain_acc)."""
    torch.manual_seed(random_state)
    np.random.seed(random_state)
    X_train = torch.tensor(np.asarray(X_train, dtype=np.float32), device=device)
    y_train = torch.tensor(np.asarray(y_train, dtype=np.int64), device=device)
    d_train = torch.tensor(np.asarray(d_train, dtype=np.int64), device=device)
    X_val = torch.tensor(np.asarray(X_val, dtype=np.float32), device=device)
    y_val = torch.tensor(np.asarray(y_val, dtype=np.int64), device=device)
    d_val = torch.tensor(np.asarray(d_val, dtype=np.int64), device=device)

    model = DANN(X_train.shape[1], n_classes, n_domains, lambd=lambd).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(X_train)
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            xb, yb, db = X_train[idx], y_train[idx], d_train[idx]
            opt.zero_grad()
            y_logit, d_logit = model(xb)
            loss_label = F.cross_entropy(y_logit, yb)
            loss_domain = F.cross_entropy(d_logit, db)
            loss = loss_label - loss_domain  # adversarial: maximise domain loss
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        y_logit, d_logit = model(X_val)
        y_pred = y_logit.argmax(1).cpu().numpy()
        d_pred = d_logit.argmax(1).cpu().numpy()
        label_acc = (y_pred == y_val.cpu().numpy()).mean()
        domain_acc = (d_pred == d_val.cpu().numpy()).mean()
    return model, float(label_acc), float(domain_acc)


def predict_dann(model, X, device: str = "cpu") -> np.ndarray:
    model.eval()
    X = torch.tensor(np.asarray(X, dtype=np.float32), device=device)
    with torch.no_grad():
        y_logit, _ = model(X)
        return y_logit.argmax(1).cpu().numpy()
