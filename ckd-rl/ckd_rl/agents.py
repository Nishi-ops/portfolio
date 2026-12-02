"""Tabular Q-Learning and Deep Q-Network agents for CKD stage assignment.

MDP (as described in the paper, Section 3.3)
--------------------------------------------
* state  : one patient's preprocessed feature vector
* action : stage assignment in {G1, G2, G3a, G3b, G4, G5}  (indices 0..5)
* reward : +1.0 exact, +0.3 adjacent stage, -0.5 two or more stages away
* gamma  : 0.92
* episode: one pass over all training patients in random order; the "next
           state" s' is the next patient in that order.

NOTE (read this before citing results)
--------------------------------------
Patients are shuffled independently each episode, so s' does not depend on
the action taken in s. The problem is therefore effectively a *contextual
bandit* and the gamma * max Q(s', .) term only adds noise. We keep it because it
is what the paper specifies; set ``gamma=0.0`` to get the (cleaner) bandit
formulation. Also note that the reward is computed from the derived stage
labels, so training is label-driven, i.e. the agents are *not* label-free.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Callable, Dict, List, Optional

import numpy as np

N_ACTIONS = 6


def stage_reward(action: int, true_stage: int) -> float:
    d = abs(int(action) - int(true_stage))
    if d == 0:
        return 1.0
    if d == 1:
        return 0.3
    return -0.5


def epsilon_schedule(episode: int, n_episodes: int, eps_start: float = 1.0, eps_end: float = 0.05) -> float:
    """Exponential decay from eps_start (episode 0) to eps_end (last episode)."""
    if n_episodes <= 1:
        return eps_end
    return float(eps_start * (eps_end / eps_start) ** (episode / (n_episodes - 1)))


# --------------------------------------------------------------------------- #
# Discretiser for the tabular agent
# --------------------------------------------------------------------------- #
class Discretizer:
    """Quantile-bin the continuous columns (5 bins); keep one-hot columns as ints."""

    def __init__(self, n_numeric: int, n_bins: int = 5):
        self.n_numeric = n_numeric
        self.n_bins = n_bins
        self.edges: List[np.ndarray] = []

    def fit(self, X: np.ndarray) -> "Discretizer":
        qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        self.edges = [np.quantile(X[:, j], qs) for j in range(self.n_numeric)]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        out = np.empty(X.shape, dtype=np.int16)
        for j in range(self.n_numeric):
            out[:, j] = np.digitize(X[:, j], self.edges[j])
        out[:, self.n_numeric:] = np.rint(X[:, self.n_numeric:]).astype(np.int16)
        return out


# --------------------------------------------------------------------------- #
# Tabular Q-Learning
# --------------------------------------------------------------------------- #
class QLearningAgent:
    def __init__(self, n_numeric: int, alpha: float = 0.1, gamma: float = 0.92, n_bins: int = 5, seed: int = 0):
        self.alpha, self.gamma = alpha, gamma
        self.disc = Discretizer(n_numeric, n_bins)
        self.rng = np.random.default_rng(seed)
        self.Q: Dict[tuple, np.ndarray] = defaultdict(lambda: np.zeros(N_ACTIONS))
        self._keys: Optional[np.ndarray] = None
        self._qmat: Optional[np.ndarray] = None
        self.history: Dict[str, list] = {"avg_reward": [], "train_stage_acc": [], "epsilon": []}

    def fit(
        self,
        X: np.ndarray,
        stages: np.ndarray,
        episodes: int = 500,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        log: Optional[Callable[[str], None]] = None,
    ) -> "QLearningAgent":
        S = self.disc.fit(X).transform(X)
        keys = [tuple(row) for row in S]
        n = len(keys)
        for ep in range(episodes):
            eps = epsilon_schedule(ep, episodes, eps_start, eps_end)
            order = self.rng.permutation(n)
            total_r = 0.0
            for i, p in enumerate(order):
                s = keys[p]
                q = self.Q[s]
                a = int(self.rng.integers(N_ACTIONS)) if self.rng.random() < eps else int(np.argmax(q))
                r = stage_reward(a, stages[p])
                total_r += r
                if i + 1 < n:
                    target = r + self.gamma * np.max(self.Q[keys[order[i + 1]]])
                else:
                    target = r
                q[a] += self.alpha * (target - q[a])
            self._refresh_cache()
            acc = float(np.mean(self.predict(X, _already_discrete=S) == stages))
            self.history["avg_reward"].append(total_r / n)
            self.history["train_stage_acc"].append(acc)
            self.history["epsilon"].append(eps)
            if log and (ep + 1) % 50 == 0:
                log(f"[Q-Learning] ep {ep + 1:4d}/{episodes}  eps={eps:.3f}  avg_reward={total_r / n:.3f}  train_stage_acc={acc:.3f}")
        return self

    # -- inference ---------------------------------------------------------- #
    def _refresh_cache(self) -> None:
        self._keys = np.array(list(self.Q.keys()), dtype=np.int16)
        self._qmat = np.array(list(self.Q.values()))

    def q_values(self, X: np.ndarray, _already_discrete: Optional[np.ndarray] = None) -> np.ndarray:
        """Q-values per patient. Unseen discretised states back off to the
        nearest visited state (L1 distance on bin indices)."""
        S = _already_discrete if _already_discrete is not None else self.disc.transform(X)
        if self._keys is None:
            self._refresh_cache()
        out = np.empty((len(S), N_ACTIONS))
        lookup = {tuple(k): i for i, k in enumerate(self._keys)}
        for i, row in enumerate(S):
            j = lookup.get(tuple(row))
            if j is None:
                j = int(np.argmin(np.abs(self._keys - row).sum(axis=1)))
            out[i] = self._qmat[j]
        return out

    def predict(self, X: np.ndarray, _already_discrete: Optional[np.ndarray] = None) -> np.ndarray:
        return np.argmax(self.q_values(X, _already_discrete), axis=1)

    @property
    def n_states_visited(self) -> int:
        return len(self.Q)


# --------------------------------------------------------------------------- #
# Deep Q-Network
# --------------------------------------------------------------------------- #
class DQNAgent:
    def __init__(
        self,
        input_dim: int,
        lr: float = 1e-3,
        gamma: float = 0.92,
        buffer_size: int = 5000,
        batch_size: int = 64,
        target_update_episodes: int = 20,
        train_every: int = 1,
        seed: int = 0,
        device: str = "cpu",
    ):
        import torch
        import torch.nn as nn

        self.torch = torch
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.device = torch.device(device)
        self.gamma, self.batch_size = gamma, batch_size
        self.buffer_size, self.target_update_episodes = buffer_size, target_update_episodes
        self.train_every = max(1, int(train_every))

        def make_net():
            return nn.Sequential(
                nn.Linear(input_dim, 128), nn.ReLU(),
                nn.Linear(128, 64), nn.ReLU(),
                nn.Linear(64, N_ACTIONS),
            ).to(self.device)

        self.net, self.target_net = make_net(), make_net()
        self.target_net.load_state_dict(self.net.state_dict())
        self.target_net.eval()
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()
        self.history: Dict[str, list] = {"avg_reward": [], "train_stage_acc": [], "epsilon": []}

    def fit(
        self,
        X: np.ndarray,
        stages: np.ndarray,
        episodes: int = 500,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        log: Optional[Callable[[str], None]] = None,
    ) -> "DQNAgent":
        torch = self.torch
        n, d = X.shape
        X = X.astype(np.float32)
        # replay buffer (circular)
        B_s = np.zeros((self.buffer_size, d), dtype=np.float32)
        B_s2 = np.zeros((self.buffer_size, d), dtype=np.float32)
        B_a = np.zeros(self.buffer_size, dtype=np.int64)
        B_r = np.zeros(self.buffer_size, dtype=np.float32)
        B_done = np.zeros(self.buffer_size, dtype=np.float32)
        ptr, size, step = 0, 0, 0

        for ep in range(episodes):
            eps = epsilon_schedule(ep, episodes, eps_start, eps_end)
            order = self.rng.permutation(n)
            total_r = 0.0
            for i, p in enumerate(order):
                s = X[p]
                if self.rng.random() < eps:
                    a = int(self.rng.integers(N_ACTIONS))
                else:
                    with torch.no_grad():
                        a = int(self.net(torch.from_numpy(s).unsqueeze(0).to(self.device)).argmax(dim=1).item())
                r = stage_reward(a, stages[p])
                total_r += r
                last = i + 1 >= n
                B_s[ptr], B_a[ptr], B_r[ptr] = s, a, r
                B_s2[ptr] = s if last else X[order[i + 1]]
                B_done[ptr] = 1.0 if last else 0.0
                ptr = (ptr + 1) % self.buffer_size
                size = min(size + 1, self.buffer_size)
                step += 1

                if size >= self.batch_size and step % self.train_every == 0:
                    idx = self.rng.integers(0, size, size=self.batch_size)
                    bs = torch.from_numpy(B_s[idx]).to(self.device)
                    bs2 = torch.from_numpy(B_s2[idx]).to(self.device)
                    ba = torch.from_numpy(B_a[idx]).to(self.device)
                    br = torch.from_numpy(B_r[idx]).to(self.device)
                    bd = torch.from_numpy(B_done[idx]).to(self.device)
                    q = self.net(bs).gather(1, ba.unsqueeze(1)).squeeze(1)
                    with torch.no_grad():
                        target = br + self.gamma * (1.0 - bd) * self.target_net(bs2).max(dim=1).values
                    loss = self.loss_fn(q, target)
                    self.opt.zero_grad()
                    loss.backward()
                    self.opt.step()

            if (ep + 1) % self.target_update_episodes == 0:
                self.target_net.load_state_dict(self.net.state_dict())

            acc = float(np.mean(self.predict(X) == stages))
            self.history["avg_reward"].append(total_r / n)
            self.history["train_stage_acc"].append(acc)
            self.history["epsilon"].append(eps)
            if log and (ep + 1) % 25 == 0:
                log(f"[DQN] ep {ep + 1:4d}/{episodes}  eps={eps:.3f}  avg_reward={total_r / n:.3f}  train_stage_acc={acc:.3f}")
        return self

    def q_values(self, X: np.ndarray) -> np.ndarray:
        torch = self.torch
        self.net.eval()
        with torch.no_grad():
            out = self.net(torch.from_numpy(X.astype(np.float32)).to(self.device)).cpu().numpy()
        self.net.train()
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.q_values(X), axis=1)
