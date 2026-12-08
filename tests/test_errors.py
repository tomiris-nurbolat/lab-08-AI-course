"""Every failure the README lists ends in a short message and a non-zero code, never a traceback."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def assert_clean_failure(result, *, nonzero=True):
    code, out, err = result
    assert code != 0 and nonzero
    assert "Traceback" not in err and "Traceback" not in out
    assert err.startswith("shoplearn: error:")
    assert len(err.strip().splitlines()) == 1  # a short message
    assert out == ""


def test_missing_checkpoint(run, tmp_path):
    assert_clean_failure(run("evaluate", tmp_path / "nope.json"))
    assert_clean_failure(run("train", "--fee", 1, "--days", 5, "--seed", 1, "--out", tmp_path / "o.json",
                             "--resume", tmp_path / "nope.json"))
    assert not (tmp_path / "o.json").exists()


def test_a_directory_is_not_a_checkpoint(run, tmp_path):
    assert_clean_failure(run("evaluate", tmp_path))


def test_truncated_checkpoint_at_every_tenth_cut(run, train, tmp_path):
    good = train(150).read_bytes()
    bad = tmp_path / "bad.json"
    for cut in range(0, len(good), max(1, len(good) // 40)):
        bad.write_bytes(good[:cut])
        assert_clean_failure(run("evaluate", bad))


def test_flipped_byte_is_caught(run, train, tmp_path):
    good = train(150).read_bytes()
    bad = tmp_path / "bad.json"
    for position in range(40, len(good) - 40, max(1, len(good) // 25)):
        damaged = bytearray(good)
        damaged[position] = damaged[position] ^ 0x01
        bad.write_bytes(bytes(damaged))
        code, out, err = run("evaluate", bad)
        # a flip may land on whitespace that JSON ignores; then the file still means the same
        if code != 0:
            assert_clean_failure((code, out, err))
        else:
            assert json.loads(out)["days_trained"] == 150


def test_garbage_and_foreign_files(run, tmp_path):
    for name, content in (("empty.json", b""), ("bin.json", bytes(range(256))),
                          ("list.json", b"[1, 2, 3]"), ("other.json", b'{"format": "something-else"}'),
                          ("null.json", b"null")):
        path = tmp_path / name
        path.write_bytes(content)
        assert_clean_failure(run("evaluate", path))


def test_unknown_version_and_missing_field(run, train, tmp_path):
    content = json.loads(train(30).read_text())
    for name, change in (("v.json", {"version": 99}), ("no_q.json", {"q": None})):
        data = dict(content)
        if change.get("q", 0) is None:
            del data["q"]
        else:
            data.update(change)
        path = tmp_path / name
        path.write_text(json.dumps(data))
        assert_clean_failure(run("evaluate", path))


def test_well_formed_file_with_wrong_content(run, train, tmp_path):
    """A forged checkpoint with a valid checksum is still refused when the tables do not fit the shop."""
    from shoplearn import checkpoint

    content = json.loads(train(30).read_text())
    content["days_trained"] = 31  # the visits no longer add up
    content["checksum"] = checkpoint._checksum(content)
    path = tmp_path / "forged.json"
    path.write_text(json.dumps(content))
    assert_clean_failure(run("evaluate", path))


@pytest.mark.parametrize("bad", [
    ("--fee", "-1"), ("--fee", "1.5"), ("--fee", "abc"), ("--days", "0"), ("--days", "-3"),
    ("--days", "x"), ("--seed", "-1"), ("--alpha", "0"), ("--alpha", "1.5"), ("--alpha", "nan"),
    ("--half-life", "0"), ("--half-life", "-1"), ("--half-life", "nan"),
    ("--epsilon", "-0.1"), ("--epsilon", "1.1"), ("--epsilon", "nan")])
def test_arguments_outside_the_allowed_range(run, tmp_path, bad):
    argv = {"--fee": "10", "--days": "5", "--seed": "1"}
    argv[bad[0]] = bad[1]
    flat = [x for pair in argv.items() for x in pair]
    if bad[0] in ("--alpha", "--half-life", "--epsilon"):
        flat += list(bad)
    out = tmp_path / "o.json"
    code, stdout, stderr = run("train", *flat, "--out", out)
    assert code != 0
    assert "Traceback" not in stderr and stdout == ""
    assert not out.exists()


def test_missing_arguments(run, tmp_path):
    for argv in (["train", "--fee", "1", "--days", "5", "--out", str(tmp_path / "o.json")],  # no --seed
                 ["train", "--days", "5", "--seed", "1", "--out", str(tmp_path / "o.json")],  # no --fee
                 ["train", "--fee", "1", "--days", "5", "--seed", "1"],  # no --out
                 ["evaluate"], ["compare", "--fee", "1", "--days", "5"], []):
        code, out, err = run(*argv)
        assert code != 0 and "Traceback" not in err and out == ""
    assert not (tmp_path / "o.json").exists()


def test_compare_needs_two_seeds(run):
    code, out, err = run("compare", "--fee", 1, "--days", 5, "--n-seeds", 1)
    assert code != 0 and out == "" and "Traceback" not in err


def test_resume_must_match_the_file(run, train, tmp_path):
    base = train(100, fee=50, seed=4)
    before = base.read_bytes()
    out = tmp_path / "next.json"
    cases = [
        ("--fee", 51, "--seed", 4),  # wrong fee
        ("--fee", 50, "--seed", 5),  # wrong seed
        ("--fee", 50, "--seed", 4, "--alpha", "0.4"),
        ("--fee", 50, "--seed", 4, "--half-life", "10"),
        ("--fee", 50, "--seed", 4, "--epsilon", "0.5"),
    ]
    for case in cases:
        assert_clean_failure(run("train", *case, "--days", 10, "--out", out, "--resume", base))
        assert not out.exists()
    assert base.read_bytes() == before  # a refused resume leaves the checkpoint untouched
    # fee and seed are required with --resume
    code, _, err = run("train", "--days", 10, "--out", out, "--resume", base)
    assert code != 0 and "Traceback" not in err and not out.exists()


def test_matching_optional_settings_are_accepted(run, train, tmp_path):
    base = train(100, fee=50, seed=4, extra=("--alpha", "0.3", "--half-life", "20", "--epsilon", "0.1"))
    code, _, err = run("train", "--fee", 50, "--seed", 4, "--days", 5, "--out", tmp_path / "n.json",
                       "--resume", base, "--alpha", "0.3", "--half-life", "20", "--epsilon", "0.1")
    assert code == 0, err


def test_failed_run_does_not_write_the_output(run, tmp_path):
    out = tmp_path / "keep.json"
    out.write_text("old content")
    run("train", "--fee", 1, "--days", 0, "--seed", 1, "--out", out)
    assert out.read_text() == "old content"


def test_unwritable_output_directory(run, tmp_path):
    assert_clean_failure(run("train", "--fee", 1, "--days", 5, "--seed", 1,
                             "--out", tmp_path / "missing_dir" / "o.json"))


def test_as_a_real_program_no_traceback(tmp_path):
    """The same checks through ``python -m shoplearn`` from the repository root."""
    broken = tmp_path / "broken.json"
    broken.write_text('{"format": "shoplearn-checkpoint", "version": 1')
    for argv in (["evaluate", str(tmp_path / "nope.json")], ["evaluate", str(broken)],
                 ["train", "--fee", "-1", "--days", "5", "--seed", "1", "--out", str(tmp_path / "o.json")]):
        done = subprocess.run([sys.executable, "-m", "shoplearn", *argv], cwd=ROOT,
                              capture_output=True, text=True)
        assert done.returncode != 0
        assert "Traceback" not in done.stderr and done.stdout == ""
        assert done.stderr.startswith("shoplearn: error:")
