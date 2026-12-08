"""Writing and reading a checkpoint: a JSON file that holds everything training needs to continue.

The tables are stored as base64 of their float64 bytes, so a round trip is exact to the bit
(decimal text would not be). A checksum over the whole content catches a damaged file; further
checks catch a file that is well formed but not one of ours.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

import lab08_core as core

from .errors import ShopLearnError
from .trainer import Settings, Training

FORMAT = "shoplearn-checkpoint"
VERSION = 1

_FIELDS = ("format", "version", "fee", "seed", "alpha", "half_life", "epsilon", "days_trained",
           "q", "visits", "env_state", "agent_rng_state", "checksum")


def _encode(array: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(array, dtype="<f8").tobytes()).decode("ascii")


def _decode(text: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    try:
        raw = base64.b64decode(text, validate=True)
    except (binascii.Error, TypeError, ValueError):
        raise ShopLearnError(f"checkpoint is damaged: '{name}' is not valid data") from None
    if len(raw) != 8 * math.prod(shape):
        raise ShopLearnError(f"checkpoint is damaged: '{name}' has the wrong size")
    return np.frombuffer(raw, dtype="<f8").reshape(shape).astype(float)


def _float_to_json(value: float) -> float | str:
    return "inf" if math.isinf(value) else value


def _float_from_json(value: Any, name: str) -> float:
    if value == "inf":
        return math.inf
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ShopLearnError(f"checkpoint is damaged: '{name}' is not a number")
    return float(value)


def _int_field(content: dict[str, Any], name: str, low: int = 0) -> int:
    value = content[name]
    if isinstance(value, bool) or not isinstance(value, int) or value < low:
        raise ShopLearnError(f"checkpoint is damaged: '{name}' is not a valid integer")
    return value


def _checksum(content: dict[str, Any]) -> str:
    body = json.dumps({k: v for k, v in content.items() if k != "checksum"},
                      sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def to_dict(training: Training) -> dict[str, Any]:
    """The checkpoint content of a training run, as plain values."""
    s = training.settings
    content: dict[str, Any] = {
        "format": FORMAT, "version": VERSION, "fee": s.fee, "seed": s.seed, "alpha": s.alpha,
        "half_life": _float_to_json(s.half_life), "epsilon": s.epsilon,
        "days_trained": training.days_trained,
        "q": _encode(training.q), "visits": _encode(training.visits),
        "env_state": training.env.get_state(),
        "agent_rng_state": training.agent_rng.bit_generator.state,
    }
    content["checksum"] = _checksum(content)
    return content


def save(training: Training, path: Path) -> None:
    """Write the checkpoint to ``path`` in one step: a failed write never damages an old file."""
    text = json.dumps(to_dict(training), allow_nan=False)
    try:
        fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    except OSError as exc:
        raise ShopLearnError(f"cannot write '{path}': {exc.strerror or exc}") from None
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except OSError as exc:
        Path(tmp_name).unlink(missing_ok=True)
        raise ShopLearnError(f"cannot write '{path}': {exc.strerror or exc}") from None


def load(path: Path) -> Training:
    """Read and check a checkpoint, and rebuild the training run it holds.

    Raises:
        ShopLearnError: If the file is missing, damaged, or not a checkpoint this program reads.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ShopLearnError(f"checkpoint '{path}' not found") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise ShopLearnError(f"cannot read checkpoint '{path}': {getattr(exc, 'strerror', None) or exc}") from None
    try:
        content = json.loads(text)
    except (ValueError, RecursionError):
        raise ShopLearnError(f"checkpoint '{path}' is damaged (not valid JSON)") from None
    if not isinstance(content, dict) or content.get("format") != FORMAT:
        raise ShopLearnError(f"'{path}' is not a shoplearn checkpoint")
    if content.get("version") != VERSION:
        raise ShopLearnError(f"checkpoint format version {content.get('version')!r} is not supported "
                             f"(this program reads version {VERSION})")
    missing = [name for name in _FIELDS if name not in content]
    if missing:
        raise ShopLearnError(f"checkpoint '{path}' is damaged: missing {', '.join(missing)}")
    if content["checksum"] != _checksum(content):
        raise ShopLearnError(f"checkpoint '{path}' is damaged (checksum does not match)")
    return _rebuild(content, path)


def _rebuild(content: dict[str, Any], path: Path) -> Training:
    settings = Settings(
        fee=_int_field(content, "fee"), seed=_int_field(content, "seed"),
        alpha=_float_from_json(content["alpha"], "alpha"),
        half_life=_float_from_json(content["half_life"], "half_life"),
        epsilon=_float_from_json(content["epsilon"], "epsilon"))
    if not 0.0 < settings.alpha <= 1.0 or settings.half_life <= 0.0 or not 0.0 <= settings.epsilon <= 1.0:
        raise ShopLearnError(f"checkpoint '{path}' is damaged: a setting is out of range")
    days = _int_field(content, "days_trained")
    params = settings.shop()
    mask = core.legal_mask(params)
    q = _decode(content["q"], mask.shape, "q")
    visits = _decode(content["visits"], mask.shape, "visits")
    if (not np.array_equal(np.isneginf(q), ~mask) or not np.isfinite(q[mask]).all()
            or (visits < 0).any() or (visits != np.floor(visits)).any() or visits[~mask].any()
            or int(visits.sum()) != days):
        raise ShopLearnError(f"checkpoint '{path}' is damaged: the tables do not fit the shop")
    env = core.InventoryEnv(params)
    try:
        env.set_state(content["env_state"])
        agent_rng = np.random.default_rng(0)
        agent_rng.bit_generator.state = content["agent_rng_state"]
    except (ValueError, TypeError, KeyError, AttributeError):
        raise ShopLearnError(f"checkpoint '{path}' is damaged: the saved random state is not valid") from None
    state = env.get_state()
    if state["stock"] is None or state["day"] != days % params.horizon:
        raise ShopLearnError(f"checkpoint '{path}' is damaged: the saved shop does not fit the days trained")
    return Training(settings, q, visits, env, agent_rng, state["stock"], days)
