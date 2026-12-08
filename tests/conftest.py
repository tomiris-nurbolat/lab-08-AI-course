"""Shared helpers: run the program in-process and read what it printed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from shoplearn.cli import main


@pytest.fixture
def run(capsys):
    """Run ``main`` with the given arguments; return ``(exit code, stdout, stderr)``."""
    def _run(*argv: str | Path) -> tuple[int, str, str]:
        try:
            code = main([str(a) for a in argv])
        except SystemExit as exit_:  # argparse exits with code 2 on a bad argument
            code = int(exit_.code)
        captured = capsys.readouterr()
        return code, captured.out, captured.err
    return _run


@pytest.fixture
def train(run, tmp_path):
    """Train and return the checkpoint path (raises if the program fails)."""
    def _train(days: int, *, name: str = "ck.json", fee: int = 200, seed: int = 3,
               resume: Path | None = None, out: Path | None = None, extra: tuple[str, ...] = ()) -> Path:
        target = out or tmp_path / name
        argv = ["train", "--fee", fee, "--days", days, "--seed", seed, "--out", target, *extra]
        if resume is not None:
            argv += ["--resume", resume]
        code, _, err = run(*argv)
        assert code == 0, err
        return target
    return _train


@pytest.fixture
def evaluate(run):
    """Evaluate a checkpoint and return the JSON object that was printed."""
    def _evaluate(path: Path) -> dict:
        code, out, err = run("evaluate", path)
        assert code == 0, err
        return json.loads(out)
    return _evaluate
