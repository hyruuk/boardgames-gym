"""k in a row: tic-tac-toe, gomoku, four-in-a-row, and Connect Four (``gravity``).

Two players place a disc in turn; the first with ``k`` of theirs in a line, straight or
diagonal, wins; a full board is a draw. With ``gravity`` a disc falls to the lowest empty cell
of its column, and a move names the column.

A state as text: the rows from the top, ``/`` between them, of ``.`` (empty), ``X`` (the first
player's disc) and ``O``; a space; who moves: ``X../.O./... O``. A move is its cell, column
letter then row number from the bottom (``b2``), or with ``gravity`` its column (``b``).

This is the package's reference game: the whole of what a game has to say, and nothing else.
"""

from __future__ import annotations

from dataclasses import dataclass

from boardgames_gym.game import Board, Cell, Game, Result, Zone, register_env, register_game

#: The four ways a line runs: along a row, down a column, and the two diagonals.
_LINES = ((0, 1), (1, 0), (1, 1), (1, -1))
_DISCS = "XO"


@dataclass(frozen=True)
class State:
    """:ivar grid: the rows from the top, each a string of ``.``, ``X`` and ``O``.
    :ivar turn: the player to move, 0 (``X``) or 1 (``O``)."""

    grid: tuple[str, ...]
    turn: int


@register_game
class KInARow(Game):
    """:raises ValueError: the board is smaller than 2 by 2 or larger than 26 by 26, or no
    line of ``k`` fits on it."""

    name = "kinarow"
    player_names = ("black", "white")
    piece_codes = {"X": "disc:black", "O": "disc:white"}
    judgements = {"win_in_1": "Can {side} win with one move?"}
    menu = {"rows": (3, 4, 5, 6, 7, 8, 9, 11, 13, 15, 19),
            "cols": (3, 4, 5, 6, 7, 8, 9, 11, 13, 15, 19), "k": (3, 4, 5, 6),
            "gravity": (False, True)}

    def __init__(self, rows: int = 3, cols: int = 3, k: int = 3, gravity: bool = False) -> None:
        sizes = {"rows": rows, "cols": cols, "k": k}
        for name, value in sizes.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"kinarow {name} {value!r}: a whole number")
        if not (2 <= rows <= 26 and 2 <= cols <= 26 and 2 <= k <= max(rows, cols)):
            raise ValueError(f"kinarow: no board of {rows} rows and {cols} columns with "
                             f"{k} in a row; rows and columns from 2 to 26, k from 2 to the "
                             f"longer side")
        self.rows, self.cols, self.k, self.gravity = rows, cols, k, bool(gravity)
        # Every line of the board long enough to hold k discs, as the cells along it.
        self._lines = []
        for down, right in _LINES:
            for first_row in range(rows):
                for first_col in range(cols):
                    if 0 <= first_row - down < rows and 0 <= first_col - right < cols:
                        continue    # a line starts on an edge, not here
                    line, row, col = [], first_row, first_col
                    while 0 <= row < rows and 0 <= col < cols:
                        line.append((row, col))
                        row, col = row + down, col + right
                    if len(line) >= k:
                        self._lines.append(tuple(line))

    def describe(self) -> dict:
        return {"rows": self.rows, "cols": self.cols, "k": self.k, "gravity": self.gravity}

    def _cell(self, row: int, col: int) -> str:
        return f"{chr(97 + col)}{self.rows - row}"

    def board(self) -> Board:
        cells = tuple(Cell(self._cell(row, col), col, row)
                      for row in range(self.rows) for col in range(self.cols))
        zones = ()
        if self.gravity:
            zones = tuple(Zone(chr(97 + col), tuple(self._cell(row, col)
                                                    for row in range(self.rows)))
                          for col in range(self.cols))
        return Board(cells=cells, zones=zones, style="grid")

    def initial(self) -> State:
        return State(("." * self.cols,) * self.rows, 0)

    def encode(self, state: State) -> str:
        return "/".join(state.grid) + " " + _DISCS[state.turn]

    def decode(self, text: str) -> State:
        grid, _, turn = text.partition(" ")
        rows = tuple(grid.split("/"))
        if (turn not in ("X", "O") or len(rows) != self.rows
                or any(len(row) != self.cols or set(row) - set(".XO") for row in rows)):
            raise ValueError(f"kinarow: {text!r} is not {self.rows} rows of {self.cols} of "
                             f"'.', 'X' and 'O', then ' X' or ' O'")
        if self.gravity and any(rows[row][col] != "." and rows[row + 1][col] == "."
                                for row in range(self.rows - 1) for col in range(self.cols)):
            raise ValueError(f"kinarow: {text!r} has a disc with nothing under it")
        return State(rows, _DISCS.index(turn))

    def to_move(self, state: State) -> int | None:
        return None if self.result(state) else state.turn

    def legal_moves(self, state: State) -> list[str]:
        if self.result(state):
            return []
        if self.gravity:
            return [chr(97 + col) for col in range(self.cols) if state.grid[0][col] == "."]
        return [self._cell(row, col) for row in range(self.rows) for col in range(self.cols)
                if state.grid[row][col] == "."]

    def apply(self, state: State, move: str) -> State:
        if move not in self.legal_moves(state):
            raise ValueError(f"kinarow: {move!r} is not a move in {self.encode(state)!r}")
        col = ord(move[0]) - 97
        if self.gravity:
            row = max(row for row in range(self.rows) if state.grid[row][col] == ".")
        else:
            row = self.rows - int(move[1:])
        filled = state.grid[row][:col] + _DISCS[state.turn] + state.grid[row][col + 1:]
        return State(state.grid[:row] + (filled,) + state.grid[row + 1:], 1 - state.turn)

    def result(self, state: State) -> Result | None:
        grid = state.grid
        for line in self._lines:
            discs = "".join(grid[row][col] for row, col in line)
            for player, disc in enumerate(_DISCS):
                if disc * self.k in discs:
                    return Result(player, f"{self.k} in a row")
        if all("." not in row for row in grid):
            return Result(None, "board full")
        return None

    def pieces(self, state: State) -> dict[str, str]:
        return {self._cell(row, col): disc for row, line in enumerate(state.grid)
                for col, disc in enumerate(line) if disc != "."}

    def judge(self, state: State, judgement: str) -> bool:
        if judgement != "win_in_1":
            return super().judge(state, judgement)
        for move in self.legal_moves(state):
            result = self.result(self.apply(state, move))
            if result is not None and result.winner == state.turn:
                return True
        return False

    def evaluate(self, state: State, player: int) -> float:
        """The stretches of ``k`` cells that only one side has discs in, each worth ten
        times more with each disc: ``player``'s, less the other side's."""
        grid, mine, total = state.grid, _DISCS[player], 0.0
        for line in self._lines:
            discs = "".join(grid[row][col] for row, col in line)
            for start in range(len(discs) - self.k + 1):
                stretch = discs[start:start + self.k].replace(".", "")
                if stretch and stretch == stretch[0] * len(stretch):
                    worth = 10.0 ** (len(stretch) - 1)
                    total += worth if stretch[0] == mine else -worth
        return total


register_env("TicTacToe-v0", "kinarow", rows=3, cols=3, k=3)
register_env("FourInARow-v0", "kinarow", rows=4, cols=9, k=4)
register_env("ConnectFour-v0", "kinarow", rows=6, cols=7, k=4, gravity=True)
register_env("Gomoku-v0", "kinarow", rows=15, cols=15, k=5)
