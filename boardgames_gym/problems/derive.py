"""Trials made from a problem: the same position, asked another way.

A problem to play has a position worth looking at, a rating, and what a design may match it
on. The same position can be asked a question the rules answer (a judgement), or carry a
cell to bring the cursor to, which asks nothing of the game and so is a control for the
presses. What is made keeps the problem's ``base_id``, so that a participant who has had one
has had the other.
"""

from __future__ import annotations

from ..game import Game, State
from .model import Problem


def asked_in(game: Game, problem: Problem) -> State:
    """The state a problem's participant answers in first: its position, after its setup."""
    state = game.decode(problem.position)
    for move in problem.setup:
        state = game.apply(state, move)
    return state


def as_judgement(game: Game, problem: Problem, judgement: str, id: str | None = None) -> Problem:
    """One of the game's judgements, asked of a problem's position: a ``judge`` problem
    with the game's words for it and the answer the rules give.

    :param id: the new problem's id; the problem's own with the judgement's name otherwise.
    :raises ValueError: the game has no such judgement.
    """
    state = asked_in(game, problem)
    answer = game.judge(state, judgement)
    side = game.player_names[game.to_move(state)]
    return Problem(
        id or f"{problem.id}-{judgement}", problem.position, format="judge",
        setup=problem.setup, question=game.judgements[judgement].format(side=side),
        answer=answer, base_id=problem.base_id, difficulty=problem.difficulty,
        covariates=problem.covariates, labels=problem.labels, provenance=problem.provenance)


def as_control(problem: Problem, target: str, id: str | None = None) -> Problem:
    """A ``locate`` problem on a problem's position: the cursor is brought to ``target``.

    :param id: the new problem's id; the problem's own with ``-locate`` otherwise.
    """
    return Problem(
        id or f"{problem.id}-locate", problem.position, format="locate", setup=problem.setup,
        target=target, base_id=problem.base_id, covariates=problem.covariates,
        provenance=problem.provenance)
