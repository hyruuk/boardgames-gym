"""Bots by their specs: what a spec names, checked once, and the bot it makes.

A spec is ``id`` or ``id?option=value&option=value``. The ids are the bots of
:data:`GENERIC_BOTS`, which play any game, and the ones a game brings itself
(:attr:`~boardgames_gym.game.Game.bots`), which come first when both have a name.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from ..game import Game
from . import Bot
from .generic import AlphaBetaBot, GreedyBot, MctsBot, RandomBot

#: The bots that play any game, by id: each is called with the game and the spec's options.
GENERIC_BOTS: Mapping[str, Callable[..., Bot]] = {
    "random": lambda game: RandomBot(), "greedy": lambda game: GreedyBot(),
    "alphabeta": AlphaBetaBot, "mcts": MctsBot}
#: The bot an env's opponent is when nothing names one.
DEFAULT_BOT = "random"


@dataclass(frozen=True)
class BotDescription:
    """A spec, taken apart and checked.

    :ivar spec: the spec as it was given.
    :ivar id: the bot's name.
    :ivar options: what follows the ``?``, each value a whole number, a number or a word.
    :ivar deterministic: whether the same state and seed always give the same move.
    """

    spec: str
    id: str
    options: dict[str, Any] = field(default_factory=dict)
    deterministic: bool = True

    def record(self) -> dict[str, Any]:
        """The description as plain data, for an episode's provenance."""
        return {"spec": self.spec, "id": self.id, "options": dict(self.options),
                "deterministic": self.deterministic}


def resolve(spec: str, game: Game) -> BotDescription:
    """What ``spec`` names for ``game``.

    :raises ValueError: the spec is not ``id`` or ``id?option=value``, no bot has the id, or
        the bot refuses the options.
    """
    if not isinstance(spec, str) or not spec:
        raise ValueError(f"bot {spec!r}: a spec such as 'random' or 'alphabeta?depth=2'")
    name, _, rest = spec.partition("?")
    options: dict[str, Any] = {}
    for pair in filter(None, rest.split("&")):
        key, equals, value = pair.partition("=")
        if not key.isidentifier() or not equals or not value:
            raise ValueError(f"bot {spec!r}: option {pair!r} is not option=value")
        options[key] = _value(value)
    makers = {**GENERIC_BOTS, **game.bots}
    if name not in makers:
        raise ValueError(f"bot {spec!r}: no bot {name!r} for {game.name}; one of "
                         f"{sorted(makers)}")
    description = BotDescription(spec, name, options)
    make(description, game)
    return description


def make(description: BotDescription, game: Game) -> Bot:
    """The bot that ``description`` names, for ``game``.

    :raises ValueError: the bot refuses the options.
    """
    maker = {**GENERIC_BOTS, **game.bots}[description.id]
    try:
        return maker(game, **description.options)
    except TypeError as error:
        raise ValueError(f"bot {description.spec!r}: {error}") from None


def _value(text: str) -> Any:
    """An option's value: a whole number or a number when it reads as one, else the word."""
    for read in (int, float):
        try:
            return read(text)
        except ValueError:
            continue
    return text
