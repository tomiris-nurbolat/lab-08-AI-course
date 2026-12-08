"""Q-learning that can stop and continue.

``advance`` is the loop of ``run_q_learning`` in ``lab08_core`` (same seeds, same step-size
schedule, same handling of the end of a 100-day episode), but the whole state of the loop lives in
a ``Training`` object, so it can be written to a checkpoint and restored.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import lab08_core as core

from .learners import epsilon_greedy, q_update

GAMMA = 0.95


@dataclass(frozen=True)
class Settings:
    """Everything that fixes the shop and the learner; a checkpoint stores it."""

    fee: int
    seed: int
    alpha: float = 0.5
    half_life: float = 50.0
    epsilon: float = 0.2

    def shop(self) -> core.ShopParams:
        """The shop with this delivery fee."""
        return core.ShopParams(order_fixed_cost=self.fee)


@dataclass
class Training:
    """The state of the Q-learning loop between two days."""

    settings: Settings
    q: np.ndarray
    visits: np.ndarray
    env: core.InventoryEnv
    agent_rng: np.random.Generator
    stock: int
    days_trained: int = 0
    mask: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.mask = core.legal_mask(self.settings.shop())


def start(settings: Settings) -> Training:
    """A new run: the table is empty and the shop is seeded as ``run_q_learning`` seeds it."""
    params = settings.shop()
    env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
    agent_rng = np.random.default_rng(agent_seed)
    env = core.InventoryEnv(params)
    mask = core.legal_mask(params)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    visits = np.zeros(mask.shape)
    stock, _ = env.reset(seed=env_seed)
    return Training(settings, q, visits, env, agent_rng, stock)


def advance(training: Training, days: int) -> None:
    """Live ``days`` more days in the shop, updating the table in place."""
    s = training.settings
    for _ in range(days):
        state = training.stock
        action = int(epsilon_greedy(training.q, state, s.epsilon, training.mask, training.agent_rng))
        next_state, reward, terminated, truncated, _ = training.env.step(action)
        step = s.alpha / (1.0 + training.visits[state, action] / s.half_life)
        training.visits[state, action] += 1
        q_update(training.q, state, action, reward, next_state, step, GAMMA, training.mask)
        training.stock = next_state
        if terminated or truncated:
            training.stock, _ = training.env.reset()  # seed=None keeps the demand stream going
        training.days_trained += 1


def greedy(training_q: np.ndarray, settings: Settings) -> core.TablePolicy:
    """The greedy policy of a table (ties go to the smaller order)."""
    return core.greedy_policy(training_q, core.legal_mask(settings.shop()), "Q-learning")
