# shoplearn

The Lab 07 shop learner as a program: it learns by Q-learning, **saves what it learned**, and continues in a
later session exactly where it stopped. The shop (a one-product shop with a delivery fee) and the three routes of
Lab 07 (order-up-to sweep, value iteration, Q-learning) come from `lab08_core.py`; the learner's three functions
are in `shoplearn/learners.py`. Discount factor: γ = 0.95 everywhere.

Needs **Python 3.12** and `numpy`.

## Install

From a fresh clone, in a new virtual environment:

```
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # exact versions (==) of numpy and pytest
```

## Use

Run everything from the repository root.

Train 5,000 days at a delivery fee of 200 tenge and save a checkpoint:

```
python -m shoplearn train --fee 200 --days 5000 --seed 1 --out ck.json
```

Continue the same run for 3,000 more days (the earlier days are **not** replayed; `--fee` and `--seed` must match
the file):

```
python -m shoplearn train --fee 200 --days 3000 --seed 1 --resume ck.json --out ck.json
```

Training 5,000 days and then resuming for 3,000 gives the same table, bit for bit, as training 8,000 days at once.

Report how good the saved policy is (prints one JSON object: `days_trained`, `fee`, `seed`, `score`, `optimum`,
`regret`, `policy`, `q_sha256`):

```
python -m shoplearn evaluate ck.json
```

Run the three routes of Lab 07 on one shop (Q-learning gets `--days` days; seeds 0 … K−1; prints one JSON object):

```
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

`compare` leaves out the wall-clock column of `Comparison.rows()`, so the same command prints the same text every
time.

| train argument | meaning | allowed |
|---|---|---|
| `--fee` | delivery fee | integer ≥ 0 |
| `--days` | days to train **in this run** | integer ≥ 1 |
| `--seed` | seed of the run | integer ≥ 0 |
| `--out` | checkpoint file to write | a path in an existing directory |
| `--resume` | checkpoint file to continue from | optional |
| `--alpha` | first step size, default 0.5 | in (0, 1] |
| `--half-life` | step-size half-life in visits, default 50 | > 0, `inf` allowed |
| `--epsilon` | exploration, default 0.2 | in [0, 1] |

## When something is wrong

A missing or damaged checkpoint, an argument that is missing or outside its range, or a `--resume` whose settings
do not match the file: the program prints one line starting with `shoplearn: error:` on standard error, exits with
a non-zero code (1, or 2 for an argument problem), shows no traceback and writes no `--out` file. A checkpoint is
written to a temporary file first and then moved into place, so a failure never damages an old checkpoint.

## Test

```
python -m pytest -q
```

The tests cover most of all the part that remembers (two sessions equal one, three sessions equal one, resume does
not replay days, the file round trip is exact), the output of `evaluate` and `compare`, and every failure above.
GitHub Actions runs them, with Python 3.12 and the pinned versions, on every push (`.github/workflows/tests.yml`).

## Layout

```
README.md  DESIGN.md  requirements.txt  pytest.ini  lab08_core.py (supplied, unchanged)
shoplearn/   __main__.py  cli.py  trainer.py  checkpoint.py  learners.py  errors.py
tests/       test_learners.py  test_resume.py  test_commands.py  test_errors.py
.github/workflows/tests.yml
```

Design decisions and what the program remembers: see `DESIGN.md`.
