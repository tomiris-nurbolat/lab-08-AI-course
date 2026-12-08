"""The three functions written in Lab 07: value iteration's backup and Q-learning's choice and update.

They keep the Lab 07 signatures, so ``check_bellman_backup`` and ``check_q_learning`` from
``lab08_core`` can test them.
"""

from __future__ import annotations

import numpy as np


def bellman_backup(p_next: np.ndarray, reward: np.ndarray, mask: np.ndarray, v: np.ndarray,
                   gamma: float) -> np.ndarray:
    """One-step lookahead of a value vector.

    Args:
        p_next: ``p_next[a, s, s2]``, probability that order ``a`` at stock ``s`` leaves ``s2``.
        reward: ``reward[s, a]``, expected reward of that order.
        mask: ``mask[s, a]``, whether the order fits (the driver ignores illegal entries).
        v: Current value vector, shape ``(states,)``.
        gamma: Discount factor.

    Returns:
        ``q[s, a] = R[s, a] + gamma * sum over s2 of P[a, s, s2] * v[s2]``, shape ``(states, actions)``.
    """
    return reward + gamma * (p_next @ v).T


def epsilon_greedy(q: np.ndarray, state: int, epsilon: float, mask: np.ndarray,
                   rng: np.random.Generator) -> int:
    """With probability ``epsilon`` a uniformly random order that fits, otherwise the best one.

    ``q`` holds ``-inf`` for orders that do not fit, so ``argmax`` never picks one; ties go to the
    smaller order.
    """
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal))
    return int(np.argmax(q[state]))


def q_update(q: np.ndarray, state: int, action: int, reward: float, next_state: int,
             alpha: float, gamma: float, mask: np.ndarray) -> None:
    """One Q-learning step on ``q[state, action]``, in place.

    The target always looks ahead from ``next_state``: the shop has no end state, so the cut of a
    100-day episode is truncation, not termination.
    """
    target = reward + gamma * np.max(q[next_state])
    q[state, action] += alpha * (target - q[state, action])
