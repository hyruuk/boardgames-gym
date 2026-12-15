"""The start menu, as data: what can be chosen, what is chosen, and the env it makes.

Nothing here draws or reads a key: the window shows the rows :meth:`StartMenu.rows` gives and
calls :meth:`StartMenu.move` and :meth:`StartMenu.change`, so the menu is tested with no
window at all.

The menu offers every registered env, and for each: the rules its game lets a menu change, a
game against a bot or the problems of one of the game's packs, and how either is played.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ..bots.registry import GENERIC_BOTS, make, resolve
from ..game import Game, envs, make_game
from ..problems.files import packs_for

#: The opponents the menu offers for any game, weakest first.
OPPONENTS = ("random", "greedy", "alphabeta?depth=1", "alphabeta?depth=2", "alphabeta?depth=3",
             "alphabeta?depth=4", "mcts?playouts=50", "mcts?playouts=200", "mcts?playouts=1000")
#: What the opponent is called when it is the game's own staircase: game after game, each
#: against a stronger bot after a game won and against a weaker one after a game lost.
STAIRCASE = "staircase"
#: The time limits the menu offers for a problem, in seconds; None for as long as it takes.
TIME_LIMITS = (None, 5.0, 10.0, 20.0, 30.0, 60.0)
#: The fixations the menu offers before a problem: none, a fixed one, one drawn from a range.
FIXATIONS = (0.0, 0.5, 1.0, (1.0, 3.0))


@dataclass
class Row:
    """One line of the menu: a name, and the value chosen among those it offers.

    :ivar key: what the row sets.
    :ivar values: what it can be set to; empty for a row that only starts something.
    """

    key: str
    label: str
    values: tuple[Any, ...] = ()
    index: int = 0

    @property
    def value(self) -> Any:
        """The value chosen."""
        return self.values[self.index] if self.values else None

    @property
    def shown(self) -> str:
        """The value chosen, as the menu writes it."""
        value = self.value
        if isinstance(value, bool):
            return "on" if value else "off"
        if value is None:
            return {"time limit": "none"}.get(self.key, "-")
        if self.key == "time limit":
            return f"{value:g} s"
        if self.key == "fixation":
            if isinstance(value, tuple):
                return f"{value[0]:g} to {value[1]:g} s"
            return f"{value:g} s" if value else "none"
        return str(value)


@dataclass(frozen=True)
class Setup:
    """What the menu, or the command line, asks to be played.

    :ivar env_id: the env, by its registered id.
    :ivar arguments: the env's arguments, over the id's own.
    :ivar on_fail: with problems, what follows a failed attempt: ``next`` or ``retry``.
    :ivar seed: the seed of the first episode; each one after it has the next.
    """

    env_id: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    on_fail: str = "next"
    seed: int = 0
    fullscreen: bool = False

    @property
    def problems(self) -> bool:
        """Whether problems are played, not games."""
        return self.arguments.get("problems") is not None

    def title(self) -> str:
        """What is played, in a line."""
        if self.problems:
            return f"{self.env_id}: problems of {self.arguments['problems']}"
        if "staircase" in self.arguments:
            return f"{self.env_id}: a staircase of {len(self.arguments['staircase'])} opponents"
        return f"{self.env_id} against {self.arguments.get('opponent', 'random')}"


class StartMenu:
    """What the player has chosen so far, and what can be chosen next.

    :param saved: what was chosen the last time, by row key; what no longer fits is left out.
    """

    def __init__(self, saved: Mapping[str, Any] | None = None) -> None:
        self._chosen: dict[str, Any] = dict(saved or {})
        self.position = 0
        self.problem = ""
        self.rows()

    def rows(self) -> list[Row]:
        """The rows to show now, from the top: they follow from what is chosen above them."""
        registered = envs()
        rows = [self._row("game", "Game", tuple(registered))]
        name, rules = registered[rows[0].value]
        as_registered = make_game(name, **rules)
        game_class = type(as_registered)
        for rule, values in game_class.menu.items():
            # A rule starts on what the env plays with when nothing is chosen.
            default = as_registered.describe().get(rule, values[0])
            offered = values if default in values else (default, *values)
            rows.append(self._row(f"rule:{rule}", rule.replace("_", " "), offered, default))
        game, self.problem = self._game(name, rules, rows)
        packs = tuple(packs_for(game)) if game is not None else ()
        rows.append(self._row("play", "Play", ("a game", "problems") if packs else ("a game",)))
        if rows[-1].value == "problems":
            rows += [self._row("pack", "Pack", packs),
                     self._row("order", "Order", ("sequence", "shuffle")),
                     self._row("time limit", "Time limit", TIME_LIMITS),
                     self._row("fixation", "Cross before", FIXATIONS),
                     self._row("on_fail", "After a fail", ("next", "retry")),
                     self._row("on_wrong", "A wrong move", ("fail", "retry")),
                     self._row("feedback", "Feedback", ("outcome", "solution", "none"))]
        elif game is not None:
            own = tuple(bot for bot in game.bots if bot not in GENERIC_BOTS)
            offered = game.opponents or (*OPPONENTS, *own)
            start_on = _nearest_that_plays(game, offered) if game.opponents else (
                "alphabeta?depth=2")
            if _plays_its_staircase(game):
                offered = (*offered, STAIRCASE)
            rows += [self._row("opponent", "Opponent", offered, start_on),
                     self._row("side", "You play", (*game.player_names, "random"))]
        rows += [self._row("show_targets", "Hints", (False, True)),
                 self._row("fullscreen", "Fullscreen", (False, True)),
                 Row("start", "Start")]
        self.position = min(self.position, len(rows) - 1)
        return rows

    def move(self, step: int) -> None:
        """Go ``step`` rows down (up, if negative), round and round."""
        self.position = (self.position + step) % len(self.rows())

    def change(self, step: int) -> None:
        """Set the row the menu is on to the value ``step`` places on, round and round."""
        row = self.rows()[self.position]
        if row.values:
            self._chosen[row.key] = row.values[(row.index + step) % len(row.values)]
            self.rows()

    def chosen(self) -> dict[str, Any]:
        """What is chosen, by row key, as plain data: what is kept for the next time."""
        return {row.key: list(row.value) if isinstance(row.value, tuple) else row.value
                for row in self.rows() if row.values}

    def setup(self) -> Setup:
        """What the rows ask to be played.

        :raises ValueError: the rules chosen cannot be played; the message says why.
        """
        if self.problem:
            raise ValueError(self.problem)
        chosen = {row.key: row.value for row in self.rows() if row.values}
        arguments = {key.removeprefix("rule:"): value for key, value in chosen.items()
                     if key.startswith("rule:")}
        arguments["show_targets"] = chosen["show_targets"]
        if chosen["play"] == "problems":
            arguments |= {"problems": chosen["pack"], "order": chosen["order"],
                          "response_seconds": chosen["time limit"],
                          "fixation_seconds": chosen["fixation"],
                          "on_wrong": chosen["on_wrong"], "feedback": chosen["feedback"]}
        else:
            arguments |= {**against(chosen["game"], chosen["opponent"]), "side": chosen["side"]}
        return Setup(chosen["game"], arguments, chosen.get("on_fail", "next"),
                     fullscreen=chosen["fullscreen"])

    def _row(self, key: str, label: str, values: tuple[Any, ...], default: Any = None) -> Row:
        """The row ``key``, on the value chosen for it if it is still offered, else on its
        default, else on its first."""
        chosen = self._chosen.get(key, default)
        if isinstance(chosen, list):
            chosen = tuple(chosen)
        index = values.index(chosen) if chosen in values else (
            values.index(default) if default in values else 0)
        return Row(key, label, values, index)

    @staticmethod
    def _game(name: str, rules: Mapping[str, Any], rows: list[Row]) -> tuple[Game | None, str]:
        """The game with the rules the rows choose, or None and why they cannot be played."""
        chosen = {row.key.removeprefix("rule:"): row.value for row in rows
                  if row.key.startswith("rule:")}
        try:
            return make_game(name, **{**rules, **chosen}), ""
        except ValueError as error:
            return None, str(error)


def against(env_id: str, opponent: str) -> dict[str, Any]:
    """The env's arguments that say who is played against: ``opponent``, or, when it is
    :data:`STAIRCASE`, the staircase of the env's game, begun a quarter of the way up. A bot
    that learns is played game after game, so that it keeps what it learns.

    :raises ValueError: the game has no such bot or no staircase, or the bot cannot be made
        on this computer.
    """
    if env_id not in envs():
        raise ValueError(f"{env_id!r} is no registered env: one of {sorted(envs())}")
    name, rules = envs()[env_id]
    game = make_game(name, **rules)
    if opponent != STAIRCASE:
        learns = getattr(make(resolve(opponent, game), game), "learns", False)
        return {"opponent": opponent, **({"games": None} if learns else {})}
    if not game.staircase:
        raise ValueError(f"{env_id} has no staircase of its own")
    return {"staircase": list(game.staircase), "staircase_start": len(game.staircase) // 4,
            "games": None}


def _plays_its_staircase(game: Game) -> bool:
    """Whether the game has a staircase and this computer can make each of its opponents."""
    try:
        return bool(game.staircase) and all(resolve(spec, game) for spec in game.staircase)
    except ValueError:
        return False


def _nearest_that_plays(game: Game, offered: tuple[str, ...]) -> str:
    """The opponent a menu starts on: the middle one of ``offered``, or the nearest to it
    that can be made on this computer."""
    middle = len(offered) // 2
    for place in sorted(range(len(offered)), key=lambda place: (abs(place - middle), place)):
        try:
            resolve(offered[place], game)
        except ValueError:
            continue
        return offered[place]
    return offered[middle]
