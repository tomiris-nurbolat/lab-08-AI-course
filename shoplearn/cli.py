"""The command line: ``python -m shoplearn train | evaluate | compare``."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import NoReturn, Sequence

import numpy as np

import lab08_core as core

from . import checkpoint
from .errors import ShopLearnError
from .learners import bellman_backup, epsilon_greedy, q_update
from .trainer import GAMMA, Settings, Training, advance, greedy, start


class _Parser(argparse.ArgumentParser):
    """An argument parser that gives a short message instead of the usage text."""

    def error(self, message: str) -> NoReturn:
        self.exit(2, f"shoplearn: error: {message} (try 'python -m shoplearn --help')\n")


def _integer(low: int):
    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"'{text}' is not an integer") from None
        if value < low:
            raise argparse.ArgumentTypeError(f"{value} is below the smallest allowed value {low}")
        return value
    return parse


def _real(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{text}' is not a number") from None
    if math.isnan(value):
        raise argparse.ArgumentTypeError("'nan' is not allowed")
    return value


def _alpha(text: str) -> float:
    value = _real(text)
    if not 0.0 < value <= 1.0:
        raise argparse.ArgumentTypeError(f"{text} is outside (0, 1]")
    return value


def _half_life(text: str) -> float:
    value = _real(text)
    if value <= 0.0:
        raise argparse.ArgumentTypeError(f"{text} must be above 0 ('inf' is allowed)")
    return value


def _epsilon(text: str) -> float:
    value = _real(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"{text} is outside [0, 1]")
    return value


def build_parser() -> argparse.ArgumentParser:
    """The parser of all three commands."""
    parser = _Parser(prog="python -m shoplearn",
                     description="Q-learning for the Lab 07 shop that remembers what it learned.")
    commands = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)

    train = commands.add_parser("train", help="learn, save a checkpoint, optionally continue one")
    train.add_argument("--fee", type=_integer(0), required=True, help="delivery fee (integer >= 0)")
    train.add_argument("--days", type=_integer(1), required=True, help="days to train in this run (>= 1)")
    train.add_argument("--seed", type=_integer(0), required=True, help="seed of the run (>= 0)")
    train.add_argument("--out", type=Path, required=True, help="checkpoint file to write")
    train.add_argument("--resume", type=Path, help="checkpoint file to continue from")
    train.add_argument("--alpha", type=_alpha, help="first step size, in (0, 1], default 0.5")
    train.add_argument("--half-life", type=_half_life, dest="half_life",
                       help="step-size half-life in visits, > 0 or inf, default 50")
    train.add_argument("--epsilon", type=_epsilon, help="exploration, in [0, 1], default 0.2")

    evaluate = commands.add_parser("evaluate", help="report how good the saved policy is")
    evaluate.add_argument("file", type=Path, help="checkpoint file")

    compare = commands.add_parser("compare", help="run the three routes of Lab 07")
    compare.add_argument("--fee", type=_integer(0), required=True, help="delivery fee (integer >= 0)")
    compare.add_argument("--days", type=_integer(1), required=True, help="days for Q-learning (>= 1)")
    compare.add_argument("--n-seeds", type=_integer(2), required=True, dest="n_seeds",
                         help="number of seeds, 0 .. K-1 (K >= 2)")
    return parser


def _same_float(a: float, b: float) -> bool:
    return a == b  # inf == inf is True; nan is rejected at parsing


def run_train(args: argparse.Namespace) -> str:
    """Train for ``--days`` days, from scratch or from a checkpoint, and save the result."""
    if args.resume is None:
        settings = Settings(fee=args.fee, seed=args.seed,
                            **{k: v for k, v in (("alpha", args.alpha), ("half_life", args.half_life),
                                                 ("epsilon", args.epsilon)) if v is not None})
        training = start(settings)
    else:
        training = checkpoint.load(args.resume)
        saved = training.settings
        if (args.fee, args.seed) != (saved.fee, saved.seed):
            raise ShopLearnError(
                f"--fee {args.fee} --seed {args.seed} do not match the checkpoint "
                f"(fee {saved.fee}, seed {saved.seed})")
        for flag, given, kept in (("--alpha", args.alpha, saved.alpha),
                                  ("--half-life", args.half_life, saved.half_life),
                                  ("--epsilon", args.epsilon, saved.epsilon)):
            if given is not None and not _same_float(given, kept):
                raise ShopLearnError(f"{flag} {given:g} does not match the checkpoint ({kept:g})")
    advance(training, args.days)
    checkpoint.save(training, args.out)
    return f"trained {args.days} days ({training.days_trained} in total); checkpoint written to {args.out}"


def q_sha256(q: np.ndarray) -> str:
    """The fingerprint of a table, as the README defines it."""
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def run_evaluate(args: argparse.Namespace) -> str:
    """Score the greedy policy of a saved table against the optimum."""
    training = checkpoint.load(args.file)
    settings = training.settings
    params = settings.shop()
    policy = greedy(training.q, settings)
    score = core.score_policy(params, policy, GAMMA)
    optimum = core.run_value_iteration(params, GAMMA, bellman_backup).score
    return json.dumps({
        "days_trained": training.days_trained, "fee": settings.fee, "seed": settings.seed,
        "score": score, "optimum": optimum, "regret": optimum - score,
        "policy": [int(order) for order in policy.probs.argmax(axis=1)],
        "q_sha256": q_sha256(training.q),
    })


def run_compare(args: argparse.Namespace) -> str:
    """Run the three routes of Lab 07 on one shop and print their numbers.

    The wall-clock column is left out: the same command must print the same table every time.
    """
    comparison = core.compare_strategies(
        Settings(fee=args.fee, seed=0).shop(), GAMMA, backup=bellman_backup,
        choose_action=epsilon_greedy, update=q_update, q_steps=args.days,
        seeds=tuple(range(args.n_seeds)))
    routes = [{k: v for k, v in row.items() if k != "seconds_per_run"} for row in comparison.rows()]
    return json.dumps({"fee": args.fee, "days": args.days, "n_seeds": args.n_seeds,
                       "optimum": comparison.optimum, "routes": routes})


_COMMANDS = {"train": run_train, "evaluate": run_evaluate, "compare": run_compare}


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command; return the exit code (0 on success, 1 for a problem the user can fix)."""
    args = build_parser().parse_args(argv)
    try:
        output = _COMMANDS[args.command](args)
    except ShopLearnError as exc:
        print(f"shoplearn: error: {exc}", file=sys.stderr)
        return 1
    print(output)
    return 0


__all__ = ["Training", "build_parser", "main", "q_sha256"]
