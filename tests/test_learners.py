"""The three Lab 07 functions still pass the supplied checks and keep their contract."""

import numpy as np

import lab08_core as core
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update


def test_supplied_checks_pass():
    core.check_bellman_backup(bellman_backup)
    core.check_q_learning(epsilon_greedy, q_update)


def test_epsilon_greedy_never_orders_what_does_not_fit():
    mask = core.legal_mask(core.ShopParams())
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    rng = np.random.default_rng(0)
    for state in range(mask.shape[0]):
        for epsilon in (0.0, 0.5, 1.0):
            for _ in range(50):
                assert mask[state, epsilon_greedy(q, state, epsilon, mask, rng)]


def test_epsilon_zero_is_greedy_with_ties_to_the_smaller_order():
    mask = core.legal_mask(core.ShopParams())
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    assert epsilon_greedy(q, 4, 0.0, mask, np.random.default_rng(0)) == 0
    q[4, 3] = 1.0
    assert epsilon_greedy(q, 4, 0.0, mask, np.random.default_rng(0)) == 3


def test_q_update_changes_only_one_entry_and_still_looks_ahead():
    mask = core.legal_mask(core.ShopParams())
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    q[7, 0] = 10.0
    before = q.copy()
    q_update(q, 2, 1, 5.0, 7, 0.5, 0.95, mask)
    assert q[2, 1] == 0.5 * (5.0 + 0.95 * 10.0)
    changed = np.argwhere(q != before)
    assert changed.tolist() == [[2, 1]]
