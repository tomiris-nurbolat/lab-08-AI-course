"""evaluate and compare print the objects the README promises."""

import hashlib
import json

import numpy as np

import lab08_core as core
from shoplearn import checkpoint, trainer
from shoplearn.learners import bellman_backup


def test_evaluate_keys_and_values(train, evaluate):
    path = train(400, fee=100, seed=2)
    result = evaluate(path)
    for key in ("days_trained", "fee", "seed", "score", "optimum", "regret", "policy", "q_sha256"):
        assert key in result
    assert (result["days_trained"], result["fee"], result["seed"]) == (400, 100, 2)
    assert result["regret"] == result["optimum"] - result["score"]
    assert result["regret"] >= -1e-9
    assert len(result["policy"]) == 11 and all(isinstance(x, int) for x in result["policy"])
    params = core.ShopParams(order_fixed_cost=100)
    assert result["optimum"] == core.run_value_iteration(params, trainer.GAMMA, bellman_backup).score
    q = checkpoint.load(path).q
    assert result["q_sha256"] == hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()
    policy = core.greedy_policy(q, core.legal_mask(params))
    assert result["policy"] == policy.probs.argmax(axis=1).tolist()
    assert result["score"] == core.score_policy(params, policy, trainer.GAMMA)


def test_evaluate_prints_exactly_one_json_object(train, run):
    code, out, err = run("evaluate", train(50))
    assert code == 0 and err == ""
    assert len(out.strip().splitlines()) == 1
    assert isinstance(json.loads(out), dict)


def test_policy_orders_are_legal(train, evaluate):
    policy = evaluate(train(2000))["policy"]
    assert all(0 <= order <= 10 - stock for stock, order in enumerate(policy))


def test_compare_output_and_determinism(run):
    args = ("compare", "--fee", 200, "--days", 500, "--n-seeds", 2)
    code, first, err = run(*args)
    assert code == 0 and err == ""
    again = run(*args)[1]
    assert first == again  # the same command gives the same table
    data = json.loads(first)
    assert (data["fee"], data["days"], data["n_seeds"]) == (200, 500, 2)
    assert [r["route"] for r in data["routes"]] == ["order-up-to sweep", "value iteration", "Q-learning"]
    by_route = {r["route"]: r for r in data["routes"]}
    assert by_route["value iteration"]["regret_mean"] == 0.0
    assert by_route["Q-learning"]["runs"] == by_route["order-up-to sweep"]["runs"] == 2
    assert by_route["Q-learning"]["env_steps"] == 500
    assert data["optimum"] == core.run_value_iteration(
        core.ShopParams(order_fixed_cost=200), trainer.GAMMA, bellman_backup).score
