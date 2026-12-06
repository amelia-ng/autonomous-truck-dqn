"""Unit tests for the RQ3 ensemble agent."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from truckrl import make_env  # noqa: E402
from truckrl.ensemble import SLOWER, EnsembleConfig, EnsembleDQN, EnsemblePolicy, coefficient_of_variation  # noqa: E402


def _agent(obs_dim=12, k=5):
    cfg = EnsembleConfig(obs_dim=obs_dim, k=k, batch_size=16, buffer_size=500)
    return EnsembleDQN(cfg, seed=0)


def test_output_shape_and_members_differ():
    agent = _agent()
    q = agent.q_values(np.random.randn(3, 12).astype(np.float32))
    assert q.shape == (5, 3, 5)
    assert np.std(q, axis=0).mean() > 1e-3  # random priors make members disagree before training


def test_priors_are_frozen_and_heads_learn():
    agent = _agent()
    rng = np.random.default_rng(0)
    for _ in range(200):
        agent.buffer.add(rng.normal(size=12), rng.integers(5), 1.0, rng.normal(size=12), 0.0)
    prior_before = [p.clone() for p in agent.q.priors.parameters()]
    head_before = [p.clone() for p in agent.q.nets.parameters()]
    for _ in range(5):
        agent.train_step()
    assert all(torch.equal(a, b) for a, b in zip(prior_before, agent.q.priors.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(head_before, agent.q.nets.parameters()))


def test_bootstrap_mask_rate():
    agent = _agent(k=7)
    for _ in range(400):
        agent.buffer.add(np.zeros(12), 0, 0.0, np.zeros(12), 0.0)
    assert abs(agent.buffer.mask[:400].mean() - 0.5) < 0.05


def test_cv_and_fallback(tmp_path):
    q = np.array([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]])
    assert coefficient_of_variation(q, 1) == 0.0
    env = make_env("cruise", "perfect")
    obs, _ = env.reset(seed=0)
    agent = EnsembleDQN(EnsembleConfig(obs_dim=obs.shape[0], k=3), seed=0)
    agent.save(tmp_path)
    (tmp_path / "threshold.json").write_text(json.dumps({"threshold": 0.0}))
    pol = EnsemblePolicy(tmp_path, fallback=True)
    assert pol.act(obs, env) == SLOWER and pol.last_fallback          # any disagreement > 0 triggers
    pol_inf = EnsemblePolicy(tmp_path, fallback=True, threshold=1e12)
    a = pol_inf.act(obs, env)
    from truckrl.ensemble import action_mask
    masked = np.where(action_mask(obs[None])[0], pol_inf.q_values(obs).mean(0), -1e9)
    assert not pol_inf.last_fallback and a == int(masked.argmax())


def test_uncertainty_feature_ablation_zeroes_sigma_and_age():
    env = make_env("cruise", "calibrated", uncertainty_features=False)
    obs, _ = env.reset(seed=0)
    for _ in range(3):
        obs, *_ = env.step(1)
    lanes, slots = env.lanes, env.slots
    block = obs[2 + lanes:-2].reshape(env.rel_lanes, slots, 8)
    assert block[:, :, 0].sum() > 0                 # objects are present ...
    assert np.all(block[:, :, 6:8] == 0.0)           # ... but sigma and age are hidden


def test_action_mask_and_masked_policy(tmp_path):
    from truckrl.ensemble import action_mask
    env = make_env("dense", "perfect")
    obs, _ = env.reset(seed=2)
    m = action_mask(obs[None])[0]
    assert m[1] and m[3] and m[4]                                  # IDLE, FASTER, SLOWER always allowed
    assert m[0] == env.lane_change_allowed(0) and m[2] == env.lane_change_allowed(2)
    agent = EnsembleDQN(EnsembleConfig(obs_dim=obs.shape[0], k=3), seed=0)
    agent.save(tmp_path)
    pol = EnsemblePolicy(tmp_path, fallback=False)
    for _ in range(20):
        a = pol.act(obs, env)
        assert m[a]                                                # never picks a masked lane change
        obs, *_ = env.step(a)
        m = action_mask(obs[None])[0]
