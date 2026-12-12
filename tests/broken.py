"""Games that each break one thing the core relies on, to show that the conformance suite
says so. They are registered under env ids that start with ``Broken``, which the test that
every game conforms leaves out."""

from __future__ import annotations

from boardgames_gym.game import register_env, register_game
from boardgames_gym.games.kinarow import KInARow
from toys import ToyPicks


@register_game
class SetOrdered(KInARow):
    """Its legal moves come out of a set: their order changes from process to process."""

    name = "brokenset"

    def legal_moves(self, state):
        return list(set(super().legal_moves(state)))


@register_game
class Forgetful(KInARow):
    """Its text loses whose turn it is on the way back."""

    name = "brokentext"

    def decode(self, text):
        state = super().decode(text)
        return type(state)(state.grid, 0)


@register_game
class Clashing(ToyPicks):
    """Every move of a cell is entered with the cell alone."""

    name = "brokenpicks"

    def picks(self, state, move):
        return (move.split(":")[0],)


@register_game
class Stuck(KInARow):
    """Its cursor never leaves the cell it is on."""

    name = "brokencursor"

    def neighbour(self, board, target, direction):
        return target


@register_game
class Endless(KInARow):
    """Its games are longer than it says they can be."""

    name = "brokenlength"
    max_plies = 3


@register_game
class Undrawable(KInARow):
    """Its pieces name a painter that does not exist."""

    name = "brokenpieces"
    piece_codes = {"X": "sprite:missing", "O": "disc:white"}


@register_game
class Lenient(KInARow):
    """It plays a move that is not legal instead of refusing it."""

    name = "brokenapply"

    def apply(self, state, move):
        if move not in self.legal_moves(state):
            return state
        return super().apply(state, move)


@register_game
class Counting(KInARow):
    """Asked a question with a yes or a no, it answers with a number."""

    name = "brokenjudge"

    def judge(self, state, judgement):
        if judgement not in self.judgements:
            return super().judge(state, judgement)
        return len(self.legal_moves(state))


for _env_id, _game in (("BrokenJudge-v0", "brokenjudge"),
                       ("BrokenSet-v0", "brokenset"), ("BrokenText-v0", "brokentext"),
                       ("BrokenPicks-v0", "brokenpicks"), ("BrokenCursor-v0", "brokencursor"),
                       ("BrokenLength-v0", "brokenlength"), ("BrokenPieces-v0", "brokenpieces"),
                       ("BrokenApply-v0", "brokenapply")):
    register_env(_env_id, _game)
