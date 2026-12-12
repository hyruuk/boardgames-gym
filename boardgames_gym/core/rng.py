"""Draws that are the same on every computer and under every version of every library.

An episode has one root number, drawn from the env's generator at ``reset``. Everything else
that is drawn in it (a fixation's length, a die, a bot's own randomness) is worked out from
that root and from what the draw is for, with the arithmetic below and nothing else. So a
savestate holds no generator: the root is enough, and a draw does not depend on how many draws
came before it.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

_MASK = (1 << 64) - 1
_T = TypeVar("_T")


def mix(*values: int) -> int:
    """One 64-bit number from several: a seed for what the values name together."""
    seed = 0x9E3779B97F4A7C15
    for value in values:
        seed = _scramble((seed ^ (value & _MASK)) + 0x9E3779B97F4A7C15)
    return seed


def _scramble(value: int) -> int:
    """SplitMix64's output function."""
    value &= _MASK
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK
    return value ^ (value >> 31)


class Draws:
    """A stream of draws from one seed (SplitMix64)."""

    def __init__(self, seed: int) -> None:
        self._state = seed & _MASK

    def bits(self) -> int:
        """The next 64 bits."""
        self._state = (self._state + 0x9E3779B97F4A7C15) & _MASK
        return _scramble(self._state)

    def below(self, bound: int) -> int:
        """A whole number from 0 up to ``bound``, not included, each as likely as the others.

        :raises ValueError: ``bound`` is less than 1.
        """
        if bound < 1:
            raise ValueError(f"nothing to draw below {bound}")
        limit = (1 << 64) - ((1 << 64) % bound)
        while True:
            drawn = self.bits()
            if drawn < limit:
                return drawn % bound

    def choice(self, things: Sequence[_T]) -> _T:
        """One of ``things``, each as likely as the others."""
        return things[self.below(len(things))]

    def weighted(self, weights: Sequence[int]) -> int:
        """The index of one of ``weights``, each as likely as its weight is large.

        :raises ValueError: a weight is negative, or they are all 0.
        """
        if any(weight < 0 for weight in weights) or sum(weights) < 1:
            raise ValueError(f"weights {list(weights)}: whole numbers, 0 or more, not all 0")
        drawn = self.below(sum(weights))
        for index, weight in enumerate(weights):
            if drawn < weight:
                return index
            drawn -= weight
        raise AssertionError("a draw below the sum of the weights falls in one of them")

    def shuffled(self, things: Sequence[_T]) -> list[_T]:
        """``things`` in a drawn order (Fisher and Yates)."""
        order = list(things)
        for last in range(len(order) - 1, 0, -1):
            other = self.below(last + 1)
            order[last], order[other] = order[other], order[last]
        return order
