"""The part that remembers: stopping and continuing must equal training once."""

import numpy as np
import pytest

import lab08_core as core
from shoplearn import checkpoint, trainer
from shoplearn.learners import epsilon_greedy, q_update


def test_training_once_is_what_run_q_learning_produces():
    """Without --resume the table is the one the Lab 07 loop would produce (same seed, steps, schedule)."""
    settings = trainer.Settings(fee=200, seed=5)
    captured = {}

    def spy_update(q, *args):
        captured["q"] = q
        q_update(q, *args)

    reference = core.run_q_learning(settings.shop(), trainer.GAMMA, 777, 5, epsilon_greedy, spy_update)
    training = trainer.start(settings)
    trainer.advance(training, 777)
    assert np.array_equal(training.q, captured["q"])
    assert core.score_policy(settings.shop(), trainer.greedy(training.q, settings), trainer.GAMMA) == reference.score


@pytest.mark.parametrize("first,second", [(1, 1), (10, 90), (99, 1), (100, 100), (150, 77), (250, 3), (1000, 523)])
def test_two_sessions_equal_one(train, evaluate, first, second):
    once = train(first + second, name="once.json")
    part = train(first, name="part.json")
    train(second, resume=part, out=part)  # --out may be the file we resume from
    a, b = evaluate(once), evaluate(part)
    assert a == b
    assert b["days_trained"] == first + second
    assert checkpoint.load(once).q.tobytes() == checkpoint.load(part).q.tobytes()


def test_three_sessions_equal_one(train, evaluate):
    once = train(300, name="once.json")
    s1 = train(120, name="s1.json")
    s2 = train(100, resume=s1, name="s2.json")
    s3 = train(80, resume=s2, name="s3.json")
    assert evaluate(s3) == evaluate(once)


def test_resume_equal_with_non_default_settings(train, evaluate):
    extra = ("--alpha", "0.3", "--half-life", "inf", "--epsilon", "0.1")
    once = train(180, name="once.json", extra=extra)
    part = train(60, name="part.json", extra=extra)
    train(120, resume=part, out=part)  # saved settings apply when the flags are left out
    assert evaluate(part) == evaluate(once)


def test_resume_does_not_replay_the_earlier_days(train, monkeypatch):
    first = train(500, name="first.json")
    calls = []
    original = core.InventoryEnv.step

    def counting_step(self, action):
        calls.append(1)
        return original(self, action)

    monkeypatch.setattr(core.InventoryEnv, "step", counting_step)
    train(25, resume=first, out=first)
    assert len(calls) == 25


def test_same_command_gives_the_same_file(train):
    a, b = train(120, name="a.json"), train(120, name="b.json")
    assert a.read_bytes() == b.read_bytes()


def test_checkpoint_round_trip_is_exact(train):
    path = train(333)
    again = checkpoint.load(path)
    assert checkpoint.to_dict(again) == checkpoint.to_dict(checkpoint.load(path))
    assert again.days_trained == 333
    assert np.isneginf(again.q).sum() == (~core.legal_mask(again.settings.shop())).sum()
