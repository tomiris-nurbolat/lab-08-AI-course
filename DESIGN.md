# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Q table (11 × 11, `-inf` for orders that do not fit) | saved, as base64 of the float64 bytes | it is the result of the learning; decimal text would lose bits, base64 of the bytes is exact |
| Visit counts of every (state, action) pair | saved | the step size of the next update is `alpha / (1 + n / half_life)`; without `n` the next update differs |
| Days trained so far | saved | `evaluate` reports it, and it is checked against the visit counts and the shop's day counter |
| Shop state: stock, day in the 100-day episode, state of the demand random generator | saved (`InventoryEnv.get_state`) | the next day of demand depends on it |
| State of the agent's own random generator (the exploration) | saved | the next ε-greedy choice depends on it |
| Settings: fee, seed, alpha, half-life, epsilon | saved | a resume must use the same settings, and `evaluate` needs the fee to build the shop |
| Format name, version, checksum | saved | to refuse a file that is not ours, is from another version, or is damaged |
| Shop parameters, legality mask | recomputed from the fee | they are a function of the fee only |
| Greedy policy, score, optimum, regret, `q_sha256` | recomputed by `evaluate` | they are a function of the table; storing them would let a stale value disagree with the table |

**Why not save only the fee, the seed and the number of days and replay them?** The program is deterministic, so
that would give the right table. I do not do it because replaying costs the whole past on every session: on my
machine, training 200,000 days took 11.16 s, resuming for 1,000 more days took 0.72 s (most of it is starting Python and
loading NumPy), and training 201,000 days from nothing (which is what replaying would do) took 9.72 s. The two
files from the resumed run and the single run were byte-for-byte identical (`fc /b` found no differences). The cost of a session would grow with the days
already trained, and resuming must not replay the earlier days. Replay would also break whenever the code or the
random number stream changes (a different NumPy version, a different step-size rule): an old run could not be
reproduced, and could not be continued. The checkpoint holds the table itself (3,237 bytes after 200,000 days),
so it is independent of the code that produced it, and its size does not grow with the days.

## 2. Tools and storage

- **Checkpoint format: JSON** (tables as base64 of the float64 bytes, SHA-256 checksum of the content).
  Alternatives: `pickle` (it can run code when it is loaded, so a damaged or foreign file is dangerous, and the
  format depends on the Python version) and NumPy's `.npz` (compact, but the random generator states are nested
  dictionaries of large integers and do not fit it without extra work). JSON is readable, safe to load, and the
  base64 makes the tables exact; the price is a file about a third larger than the raw bytes, which is small here.
- **Command line library: `argparse`** from the standard library. Alternatives: `click` or `typer` (nicer help and
  types, but one more pinned dependency to install and keep working on Python 3.12). Here the program has three
  commands and eight arguments, and `argparse` covers them; ranges are checked by small type functions, and the
  error message is shortened by overriding `ArgumentParser.error`.
- **Test tool: `pytest`.** Alternative: `unittest` (in the standard library). I chose `pytest` for `parametrize`
  (the resume test runs for many splits, the argument test for many wrong values), for fixtures that run the
  program in-process, and for `monkeypatch` (to count shop steps and show that a resume does not replay days).
- **Dependency pinning: `requirements.txt` with `==` versions** (numpy and pytest, with pytest's own
  dependencies), installed with `pip`. Alternative: `uv sync` with `uv.lock` (a faster resolver and a lock file with
  hashes). I chose `pip` because it comes with Python, so a stranger needs nothing else installed; the cost is that
  `requirements.txt` has no hashes.
- **CI: GitHub Actions** (`.github/workflows/tests.yml`): Python 3.12, `pip install -r requirements.txt`, `pytest`,
  and a short run of the program itself (train, resume, evaluate) from the repository root. The repository is on
  GitHub, so the workflow needs no other service. Alternative: run the tests only locally before each commit,
  which depends on my remembering to do it.

## 3. Failure behaviour

All of these: one line on standard error starting with `shoplearn: error:`, a non-zero exit code, no traceback,
and no `--out` file written. The checkpoint is written to a temporary file and moved into place, so even a failed
write cannot damage an earlier checkpoint.

| Failure | What the program does | Which test covers it |
|---|---|---|
| Checkpoint missing, or a directory | error, exit 1 | `test_missing_checkpoint`, `test_a_directory_is_not_a_checkpoint` |
| Checkpoint truncated at any of about 40 cut points | error (not valid JSON, or checksum) | `test_truncated_checkpoint_at_every_tenth_cut` |
| A byte changed inside the file | error (checksum does not match) | `test_flipped_byte_is_caught` |
| Empty, binary, a JSON list, `null`, or another program's JSON | error: not a shoplearn checkpoint | `test_garbage_and_foreign_files` |
| Unknown format version, or a field missing | error naming the version or the field | `test_unknown_version_and_missing_field` |
| File well formed with a correct checksum, but the tables do not fit the shop (for example visit counts that do not add up to the days trained) | error: the tables do not fit | `test_well_formed_file_with_wrong_content` |
| Argument missing or outside its allowed range (`--fee`, `--days`, `--seed`, `--alpha`, `--half-life`, `--epsilon`, `--n-seeds`, also `nan`) | error, exit 2 | `test_arguments_outside_the_allowed_range`, `test_missing_arguments`, `test_compare_needs_two_seeds` |
| `--resume` with a fee, seed, alpha, half-life or epsilon that differs from the file, or `--fee`/`--seed` left out | error, the checkpoint file is not changed | `test_resume_must_match_the_file` |
| `--out` in a directory that does not exist | error | `test_unwritable_output_directory` |
| A failed run when `--out` already holds a file | the old file stays as it was | `test_failed_run_does_not_write_the_output` |

The same cases are checked through `python -m shoplearn` as a real program in `test_as_a_real_program_no_traceback`.

**A failure I do not handle:** two processes that write the same `--out` at the same time. Each one writes its own
temporary file and moves it into place, so the file is never half written, but the one that finishes last wins and
the other session's days are lost without a message. Handling it would take a lock file around the read and the
write of a checkpoint (or a check that the checkpoint has not changed since it was read).

## 4. AI-use declaration

I used Claude (Anthropic) as a coding assistant for this repository. It helped me to plan the design (what goes
into the checkpoint, how to make a resume equal to training once), and it produced the first version of the code
in `shoplearn/` (`trainer.py`, `checkpoint.py`, `cli.py`).The three functions in `shoplearn/learners.py` are the ones I wrote in Lab 07. `lab08_core.py` is supplied and unchanged. I read the code, ran the program and the tests
myself, and checked that the numbers in this file (the timings and the checkpoint size) are ones my own commands
printed.I ran the program and the tests myself. All numbers in this file (timings and checkpoint size) are from my own commands in the terminal.
