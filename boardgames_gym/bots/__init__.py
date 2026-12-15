"""Bots: the players that are not the participant.

A bot is asked for a move with the game, the state and a seed, and answers with one of the
state's legal moves. Its answer follows from those three alone: the same state and seed give
the same move, in any process, on any computer. That is what lets an episode replay from its
seed and its actions.

A bot is named by a spec, ``id`` or ``id?option=value&option=value`` (``random``,
``alphabeta?depth=2``), which :func:`~boardgames_gym.bots.registry.resolve` checks when the env
is built, so that a wrong spec never fails in the middle of a game.

A bot may learn from the games of an episode that holds several. It says so with
``learns = True``, and has two more things. ``choose(game, state, seed, memory)`` takes what
it has kept of the games before, None before the first. ``learn(game, state, memory, player)``
gives its memory once the game that ended in ``state`` is over, in which it was ``player``.
A memory is plain data: the env keeps it in the episode's savestate and hands it back, so
nothing the bot itself keeps from one call to the next changes a move, and an episode still
replays. A bot in a process of its own learns while the result of the game is shown.

A bot may also say something of the move it chose, for the record of the tick the move is
played on: ``notes()`` gives plain data, right after ``choose``.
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
