"""Go, on boards of 2 to 19 lines a side, and capture-go.

Two players place a stone in turn, black first, on the points where the lines cross. Stones
of one colour that touch along the lines are a chain, and the empty points a chain touches
are its liberties. A chain whose last liberty is taken is captured, and taken off the board.
A stone may not be placed where its chain would have no liberty, unless it captures; nor
where it would take back at once the one stone that has just taken one (a ko).

A player may pass. The game is over after two passes in a row, or after ``move_limit`` moves,
and the score is by area: a player's stones, and the empty points that only their stones
reach; white gets ``komi`` more. The result gives the score (``black 37, white 44.5``).

Before the count, the stones that are dead are taken off (``remove_dead``). Which are dead
is found by playing the last position on a hundred times, with a beginner's moves and with
draws that follow from the position alone: a chain is dead when its points are the other
colour's at the end of two of three of those games, or more. What is less sure than that
stays, and counts as it stands; so does everything with ``remove_dead`` off, and the players
then capture what is dead before they pass. A pass is asked with the count it would leave,
and the frame shows who each point would count for: a player who sees a stone counted that
they hold for dead takes it off the board first.

With ``capture_win`` the first player to have captured that many stones wins (capture-go).

A state as text: the rows from the top, ``/`` between them, of ``.``, ``X`` (black) and ``O``
(white); who moves; the point of a ko that may not be taken back now, or ``-``; the passes
that came last; the stones black has captured, then white; the moves played:
``...../...../..X../...../..... O - 0 0 0 1``. A move is its point, the column's letter
(with no ``i``, as on a Go board) then the row's number from the bottom (``c3``), or ``pass``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from boardgames_gym.game import (Board, Cell, Game, Result, Tile, register_env, register_game)
from boardgames_gym.games.go.bots import EasyBot, SearchBot
from boardgames_gym.games.go.katago import KataGo
from boardgames_gym.games.go.playout import Points, Position, settled

#: The columns' letters: a Go board has no ``i``.
_COLUMNS = "abcdefghjklmnopqrst"
_STONES = "XO"


def _stars(size: int) -> frozenset[tuple[int, int]]:
    """The star points of a board, as rows and columns: nine on 19 lines, the four corners'
    and the middle one on 9 and on 13, none on other boards."""
    if size == 19:
        return frozenset((row, col) for row in (3, 9, 15) for col in (3, 9, 15))
    if size in (9, 13):
        near, far = (2, 6) if size == 9 else (3, 9)
        return frozenset({(near, near), (near, far), (far, near), (far, far),
                          (size // 2, size // 2)})
    return frozenset()


#: How many times the last position is played on to find the dead stones, and the part of
#: those games in which a chain is the other colour's for it to be dead.
_GAMES, _SURE = 100, 2 / 3


@dataclass(frozen=True)
class State:
    """:ivar stones: the points row by row from the top, each ``.``, ``X`` or ``O``.
    :ivar turn: the player to move, 0 (black) or 1 (white).
    :ivar ko: the point that may not be played now, by its place in ``stones``; or None.
    :ivar passes: how many passes came last, in a row.
    :ivar captures: the stones black has captured, and white.
    :ivar moves: how many moves were played, passes among them.
    :ivar area: once the game is over by passes or by the move limit, who each point counts
        for, in the order of ``stones``: ``X``, ``O``, or ``.`` for neither."""

    stones: str
    turn: int
    ko: int | None = None
    passes: int = 0
    captures: tuple[int, int] = (0, 0)
    moves: int = 0
    area: str = ""


@register_game
class Go(Game):
    """:raises ValueError: the board is smaller than 2 lines or larger than 19, ``komi`` is no
        number from 0 to 361, ``capture_win`` or ``move_limit`` is no whole number from 1, or
        ``remove_dead`` is neither true nor false."""

    name = "go"
    player_names = ("black", "white")
    piece_codes = {"X": "stone:black", "O": "stone:white"}
    menu = {"size": (5, 7, 9, 13, 19), "komi": (0.5, 5.5, 6.5, 7.5),
            "capture_win": (None, 1, 3, 5), "remove_dead": (True, False)}
    bots = {"greedy": lambda game: EasyBot(), "mcts": SearchBot, "katago": KataGo}
    opponents = ("random", "greedy", "mcts?playouts=300", "mcts?playouts=1000",
                 "katago?rank=20k", "katago?rank=15k", "katago?rank=10k", "katago?rank=5k",
                 "katago?rank=1d")
    #: Twenty steps of one rank, from 20 kyu to 1 kyu.
    staircase = tuple(f"katago?rank={rank}k" for rank in range(20, 0, -1))
    judgements = {"capture_in_1": "Can {side} capture a stone with one move?",
                  "atari": "Can a stone of {side} be captured with one move?"}

    def __init__(self, size: int = 9, komi: float = 7.5, capture_win: int | None = None,
                 move_limit: int | None = None, remove_dead: bool = True) -> None:
        if isinstance(size, bool) or not isinstance(size, int) or not 2 <= size <= 19:
            raise ValueError(f"go size {size!r}: a whole number of lines from 2 to 19")
        if isinstance(komi, bool) or not isinstance(komi, (int, float)) or not 0 <= komi <= 361:
            raise ValueError(f"go komi {komi!r}: a number from 0 to 361")
        for rule, value in (("capture_win", capture_win), ("move_limit", move_limit)):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int)
                                      or value < 1):
                raise ValueError(f"go {rule} {value!r}: a whole number from 1, or none")
        if not isinstance(remove_dead, bool):
            raise ValueError(f"go remove_dead {remove_dead!r}: true or false")
        self.size, self.komi, self.capture_win = size, komi, capture_win
        self.remove_dead = remove_dead
        #: Three moves a point end any game: enough for one that is played in earnest.
        self.move_limit = 3 * size * size if move_limit is None else move_limit
        self.max_plies = self.move_limit + 1
        self._names = tuple(f"{_COLUMNS[col]}{size - row}"
                            for row in range(size) for col in range(size))
        self._places = {name: place for place, name in enumerate(self._names)}
        # Each point's neighbours along the lines: up, left, right, down.
        self._near = tuple(
            tuple(near_row * size + near_col
                  for near_row, near_col in ((row - 1, col), (row, col - 1), (row, col + 1),
                                             (row + 1, col))
                  if 0 <= near_row < size and 0 <= near_col < size)
            for row in range(size) for col in range(size))
        self._points = Points(size)

    def describe(self) -> dict:
        return {"size": self.size, "komi": self.komi, "capture_win": self.capture_win,
                "move_limit": self.move_limit, "remove_dead": self.remove_dead}

    # ---- the board ---------------------------------------------------------------------

    def board(self) -> Board:
        stars = _stars(self.size)
        cells = tuple(Cell(self._names[row * self.size + col], col, row,
                           "star" if (row, col) in stars else "")
                      for row in range(self.size) for col in range(self.size))
        return Board(cells=cells, tiles=(Tile("pass", "pass"),), style="lines")

    def pieces(self, state: State) -> dict[str, str]:
        return {self._names[place]: stone for place, stone in enumerate(state.stones)
                if stone != "."}

    def confirm(self, state: State, move: str) -> bool:
        return move == "pass"       # a second pass ends the game: no slip of the thumb

    def _area_after(self, state: State, move: str | None) -> str:
        """Who each point counts for: in ``state`` when the game is over in it, or as it
        would if the game ended on the pass that ``move`` is."""
        if move != "pass" or self.capture_win is not None:
            return state.area
        return self.apply(state, "pass").area or self.count(state)

    def question(self, state: State, move: str) -> str:
        """A pass is asked with the count it would leave if the game ended on it."""
        area = self._area_after(state, move)
        if not area:
            return super().question(state, move)
        return (f"pass? it stands at black {area.count('X'):g}, "
                f"white {area.count('O') + self.komi:g}")

    def counted(self, state: State, move: str | None = None) -> dict[str, str]:
        """Once the game is counted, or while a pass is asked: the empty points that are a
        side's, and the stones that are dead, each with the stone of the side it counts
        for."""
        return {self._names[place]: owner
                for place, owner in enumerate(self._area_after(state, move))
                if owner != "." and state.stones[place] != owner}

    # ---- states as text ----------------------------------------------------------------

    def initial(self) -> State:
        return State("." * (self.size * self.size), 0)

    def encode(self, state: State) -> str:
        size = self.size
        rows = "/".join(state.stones[row * size:(row + 1) * size] for row in range(size))
        ko = "-" if state.ko is None else self._names[state.ko]
        return (f"{rows} {_STONES[state.turn]} {ko} {state.passes} {state.captures[0]} "
                f"{state.captures[1]} {state.moves}")

    def decode(self, text: str) -> State:
        def wrong(what: str) -> ValueError:
            return ValueError(f"go: {text!r} is not a position of a board of {self.size} "
                              f"lines: {what}")

        fields = text.split(" ") if isinstance(text, str) else []
        if len(fields) != 7:
            raise wrong("it has the rows, who moves, a ko or -, the passes, two counts of "
                        "captures and the moves played")
        rows, turn, ko, *counts = fields
        stones = rows.replace("/", "")
        if ([len(row) for row in rows.split("/")] != [self.size] * self.size
                or set(stones) - set(".XO")):
            raise wrong(f"its rows are {self.size} of {self.size} of '.', 'X' and 'O'")
        if turn not in ("X", "O"):
            raise wrong("X or O moves")
        if not all(count.isdecimal() for count in counts) or int(counts[0]) > 2:
            raise wrong("the passes are 0 to 2, and the captures and the moves whole numbers")
        if ko != "-" and (ko not in self._places or stones[self._places[ko]] != "."):
            raise wrong(f"the ko {ko!r} is no empty point")
        for place, stone in enumerate(stones):
            if stone != "." and not self._chain(stones, place)[1]:
                raise wrong(f"the stone on {self._names[place]} has no liberty")
        passes, black, white, moves = map(int, counts)
        return self._counted(State(stones, _STONES.index(turn),
                                   None if ko == "-" else self._places[ko], passes,
                                   (black, white), moves))

    # ---- the rules ---------------------------------------------------------------------

    def _chain(self, stones: str, start: int) -> tuple[set[int], set[int]]:
        """The chain that the stone on ``start`` is of, and that chain's liberties."""
        colour = stones[start]
        chain, liberties, to_visit = {start}, set(), [start]
        while to_visit:
            for near in self._near[to_visit.pop()]:
                if stones[near] == ".":
                    liberties.add(near)
                elif stones[near] == colour and near not in chain:
                    chain.add(near)
                    to_visit.append(near)
        return chain, liberties

    def _placed(self, state: State, place: int) -> State | None:
        """The state once the player to move has a stone on ``place``; None when the rules
        do not let it stand there."""
        if state.stones[place] != "." or place == state.ko:
            return None
        mine, theirs = _STONES[state.turn], _STONES[1 - state.turn]
        stones = state.stones[:place] + mine + state.stones[place + 1:]
        taken: set[int] = set()
        for near in self._near[place]:
            if stones[near] == theirs and near not in taken:
                chain, liberties = self._chain(stones, near)
                if not liberties:
                    taken |= chain
        if taken:
            stones = "".join("." if point in taken else stone
                             for point, stone in enumerate(stones))
        chain, liberties = self._chain(stones, place)
        if not liberties:
            return None
        # One stone took one stone and can be taken back from where that one stood: a ko.
        ko = min(taken) if len(taken) == len(chain) == len(liberties) == 1 else None
        captures = list(state.captures)
        captures[state.turn] += len(taken)
        return State(stones, 1 - state.turn, ko, 0, (captures[0], captures[1]),
                     state.moves + 1)

    def _can_stand(self, state: State, place: int) -> bool:
        if state.stones[place] != "." or place == state.ko:
            return False
        # With an empty point beside it, a stone has a liberty whatever it captures.
        if any(state.stones[near] == "." for near in self._near[place]):
            return True
        return self._placed(state, place) is not None

    def to_move(self, state: State) -> int | None:
        return None if self.result(state) else state.turn

    def legal_moves(self, state: State) -> list[str]:
        if self.result(state):
            return []
        return [name for place, name in enumerate(self._names)
                if self._can_stand(state, place)] + ["pass"]

    def apply(self, state: State, move: str) -> State:
        after = None
        if self.result(state) is None:
            if move == "pass":
                after = State(state.stones, 1 - state.turn, None, state.passes + 1,
                              state.captures, state.moves + 1)
            elif move in self._places:
                after = self._placed(state, self._places[move])
        if after is None:
            raise ValueError(f"go: {move!r} is not a move in {self.encode(state)!r}")
        return self._counted(after)

    def _captured_enough(self, state: State) -> int | None:
        """The player who has captured the stones that win capture-go, if one has."""
        if self.capture_win is not None:
            for player in (0, 1):
                if state.captures[player] >= self.capture_win:
                    return player
        return None

    def _counted(self, state: State) -> State:
        """``state``, with who each point counts for when it ends the game by passes or by
        the move limit."""
        if (self._captured_enough(state) is not None
                or (state.passes < 2 and state.moves < self.move_limit)):
            return state
        return replace(state, area=self.count(state))

    def count(self, state: State) -> str:
        """Who each point would count for if the game were over in ``state``: ``X``, ``O``,
        or ``.`` for neither, in the order of the state's stones. Dead stones are taken off
        first when the rules say so (the module says how they are found)."""
        return settled(self._points, state.stones, state.turn,
                       _GAMES if self.remove_dead else 0, _SURE)

    def result(self, state: State) -> Result | None:
        winner = self._captured_enough(state)
        if winner is not None:
            return Result(winner, "capture")
        if state.passes < 2 and state.moves < self.move_limit:
            return None
        area = state.area or self.count(state)
        black, white = area.count("X"), area.count("O") + self.komi
        winner = None if black == white else int(white > black)
        return Result(winner, f"black {black:g}, white {white:g}", (float(black), float(white)))

    def _area(self, stones: str) -> tuple[int, int]:
        """Each side's stones and the empty points that only its stones reach."""
        area = [stones.count("X"), stones.count("O")]
        seen: set[int] = set()
        for start, stone in enumerate(stones):
            if stone != "." or start in seen:
                continue
            region, reached, to_visit = {start}, set(), [start]
            while to_visit:
                for near in self._near[to_visit.pop()]:
                    if stones[near] != ".":
                        reached.add(stones[near])
                    elif near not in region:
                        region.add(near)
                        to_visit.append(near)
            seen |= region
            if len(reached) == 1:
                area[_STONES.index(min(reached))] += len(region)
        return area[0], area[1]

    # ---- bots and problems -------------------------------------------------------------

    def position(self, state: State) -> Position:
        """``state`` on a board that moves change in place, for the bots: each colour's
        captures so far are counted on it."""
        position = Position(self._points, state.stones, state.turn, state.ko, state.passes)
        position.captures[1:] = state.captures
        return position

    def point(self, place: int) -> str:
        """The name of the point at ``place`` of a :meth:`position`."""
        return self._names[self._points.index[place]]

    def evaluate(self, state: State, player: int) -> float:
        """By how much ``player`` leads as the board stands: on area, with the komi; and in
        capture-go, ten times as much for each stone captured more than the other side."""
        black, white = self._area(state.stones)
        lead = black - white - self.komi
        if self.capture_win is not None:
            lead += 10.0 * (state.captures[0] - state.captures[1])
        return lead if player == 0 else -lead

    def _in_atari(self, stones: str, colour: str) -> int:
        """How many chains of ``colour`` have one liberty left."""
        seen: set[int] = set()
        count = 0
        for place, stone in enumerate(stones):
            if stone == colour and place not in seen:
                chain, liberties = self._chain(stones, place)
                seen |= chain
                count += len(liberties) == 1
        return count

    def features(self, state: State) -> dict[str, int]:
        """What a trial design may match positions on: the stones on the board, the points a
        stone may be placed on, whether black moves, and each side's chains in atari."""
        mine, theirs = _STONES[state.turn], _STONES[1 - state.turn]
        return {"stones": len(state.stones) - state.stones.count("."),
                "legal": sum(self._can_stand(state, place) for place in range(len(self._names))),
                "black": int(state.turn == 0),
                "in_atari": self._in_atari(state.stones, mine),
                "can_capture": self._in_atari(state.stones, theirs)}

    def capturing_moves(self, state: State) -> list[str]:
        """The moves with which the player to move captures a stone, in the board's order."""
        found = []
        for place, name in enumerate(self._names):
            after = self._placed(state, place)
            if after is not None and after.captures != state.captures:
                found.append(name)
        return found

    def chains(self, state: State, player: int) -> list[tuple[tuple[str, ...], tuple[str, ...]]]:
        """Each chain of ``player``'s stones, as its points and its liberties, both in the
        board's order; the chains in the order of their first points."""
        seen: set[int] = set()
        found = []
        for place, stone in enumerate(state.stones):
            if stone == _STONES[player] and place not in seen:
                chain, liberties = self._chain(state.stones, place)
                seen |= chain
                found.append((tuple(self._names[point] for point in sorted(chain)),
                              tuple(self._names[point] for point in sorted(liberties))))
        return found

    def judge(self, state: State, judgement: str) -> bool:
        if judgement == "atari":
            return self._in_atari(state.stones, _STONES[state.turn]) > 0
        if judgement != "capture_in_1":
            return super().judge(state, judgement)
        return bool(self.capturing_moves(state))


register_env("Go-v0", "go")
register_env("CaptureGo-v0", "go", size=7, capture_win=1)
register_env("CaptureGo5x5-v0", "go", size=5, capture_win=1)
