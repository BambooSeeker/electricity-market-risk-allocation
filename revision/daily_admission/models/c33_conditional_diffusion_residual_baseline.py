import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEED = 20260522

EPOCHS = 26

BATCH_SIZE = 512

T_STEPS = 40

SAMPLE_STEPS = 40

N_SCENARIOS = 96

def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

class DiffusionMLP(nn.Module):
    def __init__(self, n_features: int, hidden: int = 192, time_dim: int = 32, dropout: float = 0.10):
        super().__init__()
        self.time_emb = nn.Sequential(
            nn.Linear(time_dim, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, hidden // 2),
        )
        self.net = nn.Sequential(
            nn.Linear(n_features + 1 + hidden // 2, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        self.time_dim = time_dim

    def sinusoidal_t(self, t: torch.Tensor) -> torch.Tensor:
        half = self.time_dim // 2
        freqs = torch.exp(torch.linspace(np.log(1.0), np.log(1000.0), half, device=t.device))
        args = t.float().unsqueeze(1) / freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=1)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        emb = self.time_emb(self.sinusoidal_t(t))
        z = torch.cat([x_t.view(-1, 1), cond, emb], dim=1)
        return self.net(z).squeeze(-1)

def diffusion_schedule() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    beta = torch.linspace(1e-4, 0.04, T_STEPS, device=DEVICE)
    alpha = 1.0 - beta
    alpha_bar = torch.cumprod(alpha, dim=0)
    return beta, alpha, alpha_bar

def train_diffusion(x_train: np.ndarray, y_train: np.ndarray, seed: int) -> DiffusionMLP:
    seed_all(seed)
    beta, alpha, alpha_bar = diffusion_schedule()
    model = DiffusionMLP(x_train.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    ds = TensorDataset(torch.tensor(x_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32))
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
    model.train()
    for _ in range(EPOCHS):
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            t = torch.randint(0, T_STEPS, (len(yb),), device=DEVICE)
            eps = torch.randn_like(yb)
            ab = alpha_bar[t]
            x_t = torch.sqrt(ab) * yb + torch.sqrt(1.0 - ab) * eps
            pred = model(x_t, t, xb)
            loss = nn.functional.mse_loss(pred, eps)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model

def sample_scenarios(model: DiffusionMLP, x_cond: np.ndarray, y_mean: float, y_std: float) -> np.ndarray:
    beta, alpha, alpha_bar = diffusion_schedule()
    model.eval()
    scenarios = []
    with torch.no_grad():
        for start in range(0, len(x_cond), 512):
            cond = torch.tensor(x_cond[start : start + 512], dtype=torch.float32, device=DEVICE)
            n = cond.shape[0]
            cond_rep = cond.repeat_interleave(N_SCENARIOS, dim=0)
            x_t = torch.randn(n * N_SCENARIOS, device=DEVICE)
            for step in reversed(range(SAMPLE_STEPS)):
                t = torch.full((n * N_SCENARIOS,), step, device=DEVICE, dtype=torch.long)
                eps = model(x_t, t, cond_rep)
                a = alpha[step]
                ab = alpha_bar[step]
                b = beta[step]
                mean = (x_t - (b / torch.sqrt(1.0 - ab)) * eps) / torch.sqrt(a)
                if step > 0:
                    x_t = mean + torch.sqrt(b) * torch.randn_like(x_t)
                else:
                    x_t = mean
            arr = x_t.view(n, N_SCENARIOS).cpu().numpy() * y_std + y_mean
            scenarios.append(arr)
    return np.vstack(scenarios)
