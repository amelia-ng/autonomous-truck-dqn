from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SLOWER = 4
N_ACTIONS = 5


def action_mask(obs: np.ndarray | torch.Tensor):
    """Allowed actions from the observation: its last two features say whether LANE_LEFT (0) and
    LANE_RIGHT (2) are allowed; IDLE, FASTER and SLOWER always are. Works on numpy or torch, (B, d)."""
    if isinstance(obs, torch.Tensor):
        m = torch.ones(obs.shape[0], N_ACTIONS, dtype=torch.bool, device=obs.device)
        m[:, 0], m[:, 2] = obs[:, -2] > 0.5, obs[:, -1] > 0.5
        return m
    m = np.ones((obs.shape[0], N_ACTIONS), dtype=bool)
    m[:, 0], m[:, 2] = obs[:, -2] > 0.5, obs[:, -1] > 0.5
    return m


NEG = -1e9


@dataclass
class EnsembleConfig:
    obs_dim: int
    n_actions: int = N_ACTIONS
    k: int = 7                    # ensemble size
    hidden: int = 256
    prior_scale: float = 3.0      # beta
    gamma: float = 0.99
    lr: float = 5e-4
    batch_size: int = 64
    buffer_size: int = 200_000
    mask_prob: float = 0.5        # bootstrap: each member sees each transition with this probability
    target_update: int = 1_000    # env steps between target-network copies
    grad_clip: float = 10.0
    uncertainty_features: bool = True  # False = ablation (sigma and track age zeroed in observations)


def mlp(inp: int, hidden: int, out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inp, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, out))


class EnsembleQNet(nn.Module):
    """K trainable heads + K frozen random priors. forward(obs) -> Q values, shape (K, batch, A)."""

    def __init__(self, cfg: EnsembleConfig):
        super().__init__()
        self.cfg = cfg
        self.nets = nn.ModuleList([mlp(cfg.obs_dim, cfg.hidden, cfg.n_actions) for _ in range(cfg.k)])
        self.priors = nn.ModuleList([mlp(cfg.obs_dim, cfg.hidden, cfg.n_actions) for _ in range(cfg.k)])
        for p in self.priors.parameters():
            p.requires_grad_(False)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        outs = []
        for f, p in zip(self.nets, self.priors):
            with torch.no_grad():
                prior = p(obs)
            outs.append(f(obs) + self.cfg.prior_scale * prior)
        return torch.stack(outs, dim=0)


class BootstrapReplay:
    """Plain numpy replay buffer with a per-member bootstrap mask for every transition."""

    def __init__(self, cfg: EnsembleConfig, seed: int = 0):
        n, d = cfg.buffer_size, cfg.obs_dim
        self.obs = np.zeros((n, d), np.float32)
        self.next_obs = np.zeros((n, d), np.float32)
        self.act = np.zeros(n, np.int64)
        self.rew = np.zeros(n, np.float32)
        self.done = np.zeros(n, np.float32)
        self.mask = np.zeros((n, cfg.k), np.float32)
        self.cfg, self.ptr, self.size = cfg, 0, 0
        self.rng = np.random.default_rng(seed)

    def add(self, o, a, r, o2, d):
        i = self.ptr
        self.obs[i], self.act[i], self.rew[i], self.next_obs[i], self.done[i] = o, a, r, o2, d
        self.mask[i] = self.rng.uniform(size=self.cfg.k) < self.cfg.mask_prob
        self.ptr = (self.ptr + 1) % self.cfg.buffer_size
        self.size = min(self.size + 1, self.cfg.buffer_size)

    def sample(self, n: int):
        idx = self.rng.integers(0, self.size, size=n)
        return (torch.as_tensor(self.obs[idx]), torch.as_tensor(self.act[idx]),
                torch.as_tensor(self.rew[idx]), torch.as_tensor(self.next_obs[idx]),
                torch.as_tensor(self.done[idx]), torch.as_tensor(self.mask[idx]))


class EnsembleDQN:
    """Training logic: double-DQN target per member, Huber loss weighted by the bootstrap mask."""

    def __init__(self, cfg: EnsembleConfig, seed: int = 0, device: str = "cpu"):
        torch.manual_seed(seed)
        self.cfg, self.device = cfg, device
        self.q = EnsembleQNet(cfg).to(device)
        self.q_target = copy.deepcopy(self.q).to(device)
        self.opt = torch.optim.Adam(self.q.nets.parameters(), lr=cfg.lr)
        self.buffer = BootstrapReplay(cfg, seed)

    @torch.no_grad()
    def q_values(self, obs: np.ndarray) -> np.ndarray:
        """obs (batch, d) -> Q (K, batch, A) as numpy."""
        return self.q(torch.as_tensor(obs, dtype=torch.float32, device=self.device)).cpu().numpy()

    def train_step(self) -> float:
        c = self.cfg
        o, a, r, o2, d, m = (t.to(self.device) for t in self.buffer.sample(c.batch_size))
        q_all = self.q(o)                                             # (K, B, A)
        q_sa = q_all.gather(2, a.view(1, -1, 1).expand(c.k, -1, 1)).squeeze(2)  # (K, B)
        with torch.no_grad():
            q_next_online = self.q(o2).masked_fill(~action_mask(o2).unsqueeze(0), NEG)
            a_next = q_next_online.argmax(dim=2, keepdim=True)       # double DQN: online selects (allowed only)
            q_next = self.q_target(o2).gather(2, a_next).squeeze(2)  # target evaluates
            y = r.unsqueeze(0) + c.gamma * (1.0 - d.unsqueeze(0)) * q_next
        per = F.smooth_l1_loss(q_sa, y, reduction="none")            # (K, B)
        w = m.T                                                      # (K, B) bootstrap mask
        loss = ((per * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)).sum()
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.nets.parameters(), c.grad_clip)
        self.opt.step()
        return float(loss.item())

    def update_target(self):
        self.q_target.load_state_dict(self.q.state_dict())

    # -------------------------------------------------------------- save / load
    def save(self, out_dir: str | Path):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(self.q.state_dict(), out / "ensemble.pt")
        (out / "ensemble_config.json").write_text(json.dumps(asdict(self.cfg), indent=2))

    @staticmethod
    def load_net(model_dir: str | Path) -> EnsembleQNet:
        model_dir = Path(model_dir)
        cfg = EnsembleConfig(**json.loads((model_dir / "ensemble_config.json").read_text()))
        net = EnsembleQNet(cfg)
        net.load_state_dict(torch.load(model_dir / "ensemble.pt", map_location="cpu"))
        net.eval()
        return net


def coefficient_of_variation(q: np.ndarray, action: int) -> float:
    """q: (K, A) for one state. c_v of the chosen action's value across members."""
    vals = q[:, action]
    return float(vals.std() / (abs(vals.mean()) + 1e-6))


class EnsemblePolicy:
    """Test-time policy. `fallback=False` gives the 'ensemble without fallback' ablation."""

    def __init__(self, model_dir: str | Path, fallback: bool = True, threshold: float | None = None,
                 name: str = "ensemble"):
        torch.set_num_threads(1)
        self.net = EnsembleDQN.load_net(model_dir)
        self.fallback = fallback
        thr_file = Path(model_dir) / "threshold.json"
        if threshold is None and thr_file.exists():
            threshold = json.loads(thr_file.read_text())["threshold"]
        if fallback and threshold is None:
            raise ValueError(f"No threshold given and {thr_file} missing; run scripts/calibrate_threshold.py")
        self.threshold = threshold
        self.name = name
        self.last_cv, self.last_fallback = 0.0, False

    @torch.no_grad()
    def q_values(self, obs: np.ndarray) -> np.ndarray:
        return self.net(torch.as_tensor(obs[None], dtype=torch.float32))[:, 0, :].numpy()  # (K, A)

    def act(self, obs, env) -> int:
        obs = np.asarray(obs, np.float32)
        q = self.q_values(obs)
        mean = np.where(action_mask(obs[None])[0], q.mean(axis=0), NEG)
        a = int(mean.argmax())
        self.last_cv = coefficient_of_variation(q, a)
        self.last_fallback = bool(self.fallback and self.last_cv > self.threshold)
        return SLOWER if self.last_fallback else a

    def reset(self):
        self.last_cv, self.last_fallback = 0.0, False
