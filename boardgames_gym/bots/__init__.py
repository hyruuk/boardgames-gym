"""Bots: the players that are not the participant.

A bot is asked for a move with the game, the state and a seed, and answers with one of the
state's legal moves. Its answer follows from those three alone: the same state and seed give
the same move, in any process, on any computer. That is what lets an episode replay from its
seed and its actions.

A bot is named by a spec, ``id`` or ``id?option=value&option=value`` (``random``,
``alphabeta?depth=2``), which :func:`~boardgames_gym.bots.registry.resolve` checks when the env
is built, so that a wrong spec never fails in the middle of a game.
"""

from __future__ import annotations

from typing import Protocol

from ..game import Game, State


class Unavailable(ValueError):
    """A bot cannot be made here: its moves come from a program, or from a file, that is not
    on this computer, or it does not play the game by these rules. The message says which,
    and how to get what is missing."""


class Bot(Protocol):
    """A player that is not the participant."""

    def choose(self, game: Game, state: State, seed: int) -> str:
        """The move to play in ``state``, one of ``game.legal_moves(state)``; what is drawn
        to choose it is drawn from ``seed`` alone."""
