"""The one error type the program shows to the user as a short message."""

from __future__ import annotations


class ShopLearnError(Exception):
    """A problem the user can fix (a bad argument, a missing or damaged checkpoint)."""
