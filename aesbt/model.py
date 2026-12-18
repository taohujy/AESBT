# -*- coding: utf-8 -*-
"""
AESBT core model: an age-aware mixture-of-experts architecture for survival
analysis.

Patients are encoded into a shared latent representation; a set of parallel
survival experts each predicts a patient-specific log-risk from that
representation, and a gating network — which also receives the patient's age
as input — blends the experts into a single integrated risk score. An additive
age main-effect term completes the model. All components are trained jointly
under a Cox partial-likelihood objective.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler


def cox_ph_loss(log_risk, durations, events, eps=1e-8):
    """Negated Cox partial log-likelihood (higher log_risk = higher hazard)."""
    risk = log_risk - log_risk.max()
    exp_risk = torch.exp(risk)
    n_events = int(events.sum())
    if n_events == 0:
        return torch.tensor(0.0, device=log_risk.device)
    mask = (durations.unsqueeze(0) >= durations.unsqueeze(1)).float()
    risk_set_sum = mask @ exp_risk + eps
    return -torch.sum(events * (risk - torch.log(risk_set_sum))) / n_events


class _GatingNet(nn.Module):
    """Age-aware gating network that routes patients to experts."""

    def __init__(self, latent_dim, num_experts):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + 1, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, num_experts),
        )

    def forward(self, latent, age):
        return self.net(torch.cat([latent, age], dim=-1))


class AESBTModel(nn.Module):
    """Age-aware mixture-of-experts survival model."""

    def __init__(self, num_features, num_experts=2, latent_dim=32, dropout=0.1):
        super().__init__()
        self.num_experts = num_experts
        self.encoder = nn.Sequential(
            nn.Linear(num_features, latent_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.experts = nn.ModuleList(
            [nn.Linear(latent_dim, 1) for _ in range(num_experts)]
        )
        self.gating = _GatingNet(latent_dim, num_experts)
        self.age_main = nn.Linear(1, 1, bias=False)

    def forward(self, x_gene, age):
        latent = self.encoder(x_gene)
        expert_risk = torch.cat([e(latent) for e in self.experts], dim=-1)
        weights = F.softmax(self.gating(latent, age), dim=-1)
        risk = (weights * expert_risk).sum(dim=-1) + self.age_main(age).squeeze(-1)
        return risk, weights


class AESBTTrainer:
    """Scikit-learn-style trainer for AESBTModel.

    Parameters are exposed so users can adapt the model to their own data;
    the values below are sensible defaults for moderately sized expression
    matrices.
    """

    def __init__(self, num_experts=2, latent_dim=32, dropout=0.1,
                 epochs=600, lr=1e-3, weight_decay=1e-4, seed=0, device=None):
        self.cfg = dict(num_experts=num_experts, latent_dim=latent_dim,
                        dropout=dropout, epochs=epochs, lr=lr,
                        weight_decay=weight_decay, seed=seed)
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.scaler_x = StandardScaler()
        self.scaler_age = StandardScaler()
        self.model = None

    def fit(self, X_train, age_train, T_train, E_train):
        """Fit on (expression, age, time, event). Scalers are fitted on the
        training fold only; prediction never sees outcomes."""
        torch.manual_seed(self.cfg['seed'])
        np.random.seed(self.cfg['seed'])
        X = self.scaler_x.fit_transform(X_train).astype(np.float32)
        age = self.scaler_age.fit_transform(
            age_train.reshape(-1, 1)).astype(np.float32)

        self.model = AESBTModel(
            num_features=X.shape[1],
            num_experts=self.cfg['num_experts'],
            latent_dim=self.cfg['latent_dim'],
            dropout=self.cfg['dropout'],
        ).to(self.device)

        X_t = torch.tensor(X, device=self.device)
        age_t = torch.tensor(age, device=self.device)
        T_t = torch.tensor(T_train, dtype=torch.float32, device=self.device)
        E_t = torch.tensor(E_train, dtype=torch.float32, device=self.device)

        opt = torch.optim.AdamW(
            self.model.parameters(), lr=self.cfg['lr'],
            weight_decay=self.cfg['weight_decay'])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=self.cfg['epochs'])

        self.model.train()
        for _ in range(self.cfg['epochs']):
            opt.zero_grad()
            risk, _ = self.model(X_t, age_t)
            loss = cox_ph_loss(risk, T_t, E_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
            opt.step()
            sched.step()
        self.model.eval()
        return self

    def predict_risk(self, X, age):
        """Predicted integrated log-risk (higher = worse prognosis)."""
        self.model.eval()
        X_s = self.scaler_x.transform(X).astype(np.float32)
        age_s = self.scaler_age.transform(age.reshape(-1, 1)).astype(np.float32)
        with torch.no_grad():
            risk, _ = self.model(
                torch.tensor(X_s, device=self.device),
                torch.tensor(age_s, device=self.device),
            )
        return risk.cpu().numpy()

    def predict_expert_weights(self, X, age):
        """Soft gating weights (N, num_experts)."""
        self.model.eval()
        X_s = self.scaler_x.transform(X).astype(np.float32)
        age_s = self.scaler_age.transform(age.reshape(-1, 1)).astype(np.float32)
        with torch.no_grad():
            _, w = self.model(
                torch.tensor(X_s, device=self.device),
                torch.tensor(age_s, device=self.device),
            )
        return w.cpu().numpy()
