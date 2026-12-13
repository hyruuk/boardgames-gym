"""Toy games: each exists to use a part of the game interface that no shipped game uses yet.

``toydice`` draws moves (a die), plays forced moves (a pass with no choice), enters a move
with two picks, stacks two pieces on one cell and draws a board of hexagons. ``toypicks``
has choices picked with the option buttons, a tile, a move that asks "sure?" in words of
its own, cells that count for a side, pieces that count, a board turned for the second
player, and a board of lines.

They are registered by ``tests/conftest.py``, so the conformance suite checks them as it
checks any game.
"""

from __future__ import annotations

from dataclasses import dataclass

from boardgames_gym.game import (CHANCE, Board, Cell, Choice, Game, Piece, Result, Tile,
                                 register_env, register_game)


@dataclass(frozen=True)
class DiceState:
    """:ivar pawns: how far each player's pawn is along the track.
    :ivar die: what was rolled, or 0 before the roll."""

    pawns: tuple[int, int]
    turn: int
    die: int


@register_game
class ToyDice(Game):
    """Two pawns race along a track. A turn is a roll of 1 to 3, then the pawn moves that
    far; a roll that would overshoot the last cell is a pass. The first pawn home wins.

    A state as text: the two pawns' cells, who moves (``A`` or ``B``), the die (0 before the
    roll): ``0 3 A 2``. A move is ``roll2``, ``c3-c5`` or ``pass``.
    """

    name = "toydice"
    player_names = ("red", "blue")
    piece_codes = {"A": "disc:red", "B": "disc:blue", "both": "disc:green"}

    def __init__(self, length: int = 8) -> None:
        if isinstance(length, bool) or not isinstance(length, int) or not 3 <= length <= 20:
            raise ValueError(f"toydice length {length!r}: a whole number from 3 to 20")
        self.length = length

    def describe(self) -> dict:
        return {"length": self.length}

    def board(self) -> Board:
        return Board(cells=tuple(Cell(f"c{place}", place, 0) for place in range(self.length)),
                     style="hex")

    def initial(self) -> DiceState:
        return DiceState((0, 0), 0, 0)

    def encode(self, state: DiceState) -> str:
        return f"{state.pawns[0]} {state.pawns[1]} {'AB'[state.turn]} {state.die}"

    def decode(self, text: str) -> DiceState:
        parts = text.split(" ")
        if (len(parts) != 4 or parts[2] not in ("A", "B")
                or not all(part.isdecimal() for part in (parts[0], parts[1], parts[3]))):
            raise ValueError(f"toydice: {text!r} is not two cells, A or B, and a die")
        first, second, die = int(parts[0]), int(parts[1]), int(parts[3])
        if max(first, second) >= self.length or die > 3:
            raise ValueError(f"toydice: {text!r} is off the track of {self.length} or its die")
        return DiceState((first, second), "AB".index(parts[2]), die)

    def result(self, state: DiceState) -> Result | None:
        for player in (0, 1):
            if state.pawns[player] == self.length - 1:
                return Result(player, "home")
        return None

    def to_move(self, state: DiceState) -> int | None:
        if self.result(state):
            return None
        return CHANCE if state.die == 0 else state.turn

    def legal_moves(self, state: DiceState) -> list[str]:
        if self.result(state):
            return []
        if state.die == 0:
            return ["roll1", "roll2", "roll3"]
        here = state.pawns[state.turn]
        if here + state.die >= self.length:
            return ["pass"]
        return [f"c{here}-c{here + state.die}"]

    def chance_outcomes(self, state: DiceState) -> list[tuple[str, int]]:
        return [("roll1", 1), ("roll2", 1), ("roll3", 1)]

    def forced(self, state: DiceState) -> str | None:
        return "pass" if state.die and self.legal_moves(state) == ["pass"] else None

    def apply(self, state: DiceState, move: str) -> DiceState:
        if move not in self.legal_moves(state):
            raise ValueError(f"toydice: {move!r} is not a move in {self.encode(state)!r}")
        if move.startswith("roll"):
            return DiceState(state.pawns, state.turn, int(move[4:]))
        pawns = list(state.pawns)
        if move != "pass":
            pawns[state.turn] += state.die
        return DiceState((pawns[0], pawns[1]), 1 - state.turn, 0)

    def picks(self, state: DiceState, move: str) -> tuple[str, ...]:
        return tuple(move.split("-"))

    def pieces(self, state: DiceState) -> dict[str, Piece | str]:
        first, second = state.pawns
        if first == second:
            return {f"c{first}": Piece("both", 2)}
        return {f"c{first}": "A", f"c{second}": "B"}


@dataclass(frozen=True)
class PicksState:
    """:ivar seeds: how many seeds are on each cell, in the board's order.
    :ivar passes: how many passes were just played, one after the other."""

    seeds: tuple[int, ...]
    turn: int
    passes: int


@register_game
class ToyPicks(Game):
    """Players add one seed or two to a cell in turn, or pass; the one who brings the total
    to ``goal`` wins, and two passes in a row are a draw.

    A state as text: the seeds on each cell, commas between them; who moves; the passes just
    played: ``0,2,0,1 A 0``. A move is ``a1:small`` (one seed on ``a1``), ``a1:big`` (two),
    or ``pass``.
    """

    name = "toypicks"
    player_names = ("south", "north")
    piece_codes = {"seed": "stone:white"}
    _cells = ("a2", "b2", "a1", "b1")

    def __init__(self, goal: int = 6, style: str = "squares") -> None:
        if isinstance(goal, bool) or not isinstance(goal, int) or not 1 <= goal <= 50:
            raise ValueError(f"toypicks goal {goal!r}: a whole number from 1 to 50")
        if style not in ("squares", "lines"):
            raise ValueError(f"toypicks style {style!r}: 'squares' or 'lines'")
        self.goal, self.style = goal, style

    def describe(self) -> dict:
        return {"goal": self.goal, "style": self.style}

    def board(self) -> Board:
        cells = tuple(Cell(cell, place % 2, place // 2) for place, cell in enumerate(self._cells))
        return Board(cells=cells, tiles=(Tile("pass", "pass"),),
                     choices=(Choice("small", "one seed"), Choice("big", "two seeds")),
                     style=self.style, flip_for=(1,))

    def initial(self) -> PicksState:
        return PicksState((0, 0, 0, 0), 0, 0)

    def encode(self, state: PicksState) -> str:
        return f"{','.join(map(str, state.seeds))} {'AB'[state.turn]} {state.passes}"

    def decode(self, text: str) -> PicksState:
        parts = text.split(" ")
        seeds = parts[0].split(",") if parts else []
        if (len(parts) != 3 or len(seeds) != 4 or not all(seed.isdecimal() for seed in seeds)
                or parts[1] not in ("A", "B") or parts[2] not in ("0", "1", "2")):
            raise ValueError(f"toypicks: {text!r} is not four counts, A or B, and 0 to 2 passes")
        return PicksState(tuple(map(int, seeds)), "AB".index(parts[1]), int(parts[2]))

    def result(self, state: PicksState) -> Result | None:
        if sum(state.seeds) >= self.goal:
            return Result(1 - state.turn, f"{self.goal} seeds")
        if state.passes >= 2:
            return Result(None, "two passes")
        return None

    def to_move(self, state: PicksState) -> int | None:
        return None if self.result(state) else state.turn

    def legal_moves(self, state: PicksState) -> list[str]:
        if self.result(state):
            return []
        return [f"{cell}:{size}" for cell in self._cells for size in ("small", "big")] + ["pass"]

    def apply(self, state: PicksState, move: str) -> PicksState:
        if move not in self.legal_moves(state):
            raise ValueError(f"toypicks: {move!r} is not a move in {self.encode(state)!r}")
        if move == "pass":
            return PicksState(state.seeds, 1 - state.turn, state.passes + 1)
        cell, size = move.split(":")
        seeds = list(state.seeds)
        seeds[self._cells.index(cell)] += 1 if size == "small" else 2
        return PicksState(tuple(seeds), 1 - state.turn, 0)

    def picks(self, state: PicksState, move: str) -> tuple[str, ...]:
        return tuple(move.split(":"))

    def confirm(self, state: PicksState, move: str) -> bool:
        return move == "pass"

    def question(self, state: PicksState, move: str) -> str:
        return f"pass? {sum(state.seeds)} of {self.goal} seeds are down"

    def counted(self, state: PicksState, move: str | None = None) -> dict[str, str]:
        """While a pass is asked, and once a side has won: the cells with no seed."""
        result = self.result(state)
        if move is None and (result is None or result.winner is None):
            return {}
        return {cell: "seed" for cell, count in zip(self._cells, state.seeds) if not count}

    def pieces(self, state: PicksState) -> dict[str, Piece | str]:
        return {cell: Piece("seed", count) for cell, count in zip(self._cells, state.seeds)
                if count}


register_env("ToyDice-v0", "toydice")
register_env("ToyPicks-v0", "toypicks")
register_env("ToyPicksLines-v0", "toypicks", style="lines")
