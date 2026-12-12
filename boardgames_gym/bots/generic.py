"""The bots that play any game: they need nothing of a game but its rules."""

from __future__ import annotations

from ..core.rng import Draws
from ..game import Game, State


class RandomBot:
    """Plays any legal move, each as likely as the others."""

    def choose(self, game: Game, state: State, seed: int) -> str:
        return Draws(seed).choice(game.legal_moves(state))
