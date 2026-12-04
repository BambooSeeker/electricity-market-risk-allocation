import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEED = 20260522

EPOCHS = 42

BATCH_SIZE = 512

ENSEMBLE_SEEDS = [0, 7, 19, 31]

QUANTILES = np.array([0.05, 0.10, 0.20, 0.50, 0.90, 0.95], dtype=np.float32)

def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

class QuantileMLP(nn.Module):
    def __init__(self, n_features: int, hidden: int = 256, dropout: float = 0.12):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
        )
        self.quant = nn.Linear(hidden // 2, len(QUANTILES))
        self.cls = nn.Linear(hidden // 2, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.trunk(x)
        q = torch.sort(self.quant(z), dim=1).values
        logit = self.cls(z).squeeze(-1)
        return q, logit

def pinball_loss(q_pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    qs = torch.tensor(QUANTILES, device=q_pred.device).view(1, -1)
    err = y.view(-1, 1) - q_pred
    return torch.maximum(qs * err, (qs - 1.0) * err).mean()

def train_one(x_train: np.ndarray, y_train: np.ndarray, tau: float, seed: int) -> QuantileMLP:
    seed_all(seed)
    model = QuantileMLP(x_train.shape[1]).to(DEVICE)
    y_tail = (y_train < tau).astype(np.float32)
    pos = y_tail.sum()
    pos_weight = torch.tensor([(len(y_tail) - pos) / max(pos, 1.0)], device=DEVICE)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    ds = TensorDataset(torch.tensor(x_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32), torch.tensor(y_tail, dtype=torch.float32))
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
    model.train()
    for _ in range(EPOCHS):
        for xb, yb, tb in loader:
            xb, yb, tb = xb.to(DEVICE), yb.to(DEVICE), tb.to(DEVICE)
            q, logit = model(xb)
            loss = pinball_loss(q, yb) + 0.30 * bce(logit, tb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model

def predict_ensemble(models: list[QuantileMLP], x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    q_parts, p_parts = [], []
    for model in models:
        model.eval()
        qs, ps = [], []
        with torch.no_grad():
            for i in range(0, len(x), 4096):
                xb = torch.tensor(x[i : i + 4096], dtype=torch.float32, device=DEVICE)
                q, logit = model(xb)
                qs.append(q.cpu().numpy())
                ps.append(torch.sigmoid(logit).cpu().numpy())
        q_parts.append(np.vstack(qs))
        p_parts.append(np.concatenate(ps))
    return np.mean(q_parts, axis=0), np.mean(p_parts, axis=0)
