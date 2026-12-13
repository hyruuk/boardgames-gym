"""Go played fast: for the bots, and for what counts at the end of a game.

The rules of :mod:`boardgames_gym.games.go` once more, on a board that moves change in place:
a list with an edge all round the points, so that a step off the board needs no test. A game
is played on to its end here with the moves a beginner finds: take what can be taken, save
what is about to be, and never fill an eye of one's own.
"""

from __future__ import annotations

from functools import lru_cache
from zlib import crc32

from boardgames_gym.core.rng import Draws, mix

EMPTY, BLACK, WHITE, EDGE = 0, 1, 2, 3
_SIGNS = ".XO"
#: What the games that settle a count are drawn from, with the position.
_SEED = 0x60C0DE
#: A game played on is stopped after this many moves a point, whatever goes round in it.
MOVES_A_POINT = 3


class Points:
    """The points of a board of ``size`` lines, as places in a list with an edge round them.

    :ivar inside: the place of each point, row by row from the top.
    :ivar index: for each place, where its point is in ``inside``; -1 for the edge.
    :ivar near: for each place of a point, the four places beside it.
    :ivar corners: for each place of a point, the four places at its corners.
    """

    def __init__(self, size: int) -> None:
        self.size = size
        width = size + 2
        self.inside = tuple((row + 1) * width + col + 1
                            for row in range(size) for col in range(size))
        self.blank = [EDGE] * (width * width)
        self.index = [-1] * (width * width)
        near: list[tuple[int, ...]] = [()] * (width * width)
        corners: list[tuple[int, ...]] = [()] * (width * width)
        for index, place in enumerate(self.inside):
            self.blank[place] = EMPTY
            self.index[place] = index
            near[place] = (place - width, place - 1, place + 1, place + width)
            corners[place] = (place - width - 1, place - width + 1, place + width - 1,
                              place + width + 1)
        self.near, self.corners = tuple(near), tuple(corners)


class Position:
    """A position that moves change in place.

    :param stones: the points row by row from the top, each ``.``, ``X`` or ``O``.
    :param turn: who moves, 0 (black) or 1 (white).
    :param ko: the point that may not be played now, by its place in ``stones``; or None.
    :ivar points: what is on each place: EMPTY, BLACK, WHITE or EDGE.
    :ivar turn: the colour to move, BLACK or WHITE.
    :ivar ko: the place that may not be played now, or 0.
    :ivar passes: how many passes came last, in a row.
    :ivar captures: the stones each colour has taken here, by colour.
    """

    __slots__ = ("board", "points", "turn", "ko", "passes", "captures", "_seen", "_stamp")

    def __init__(self, board: Points, stones: str, turn: int, ko: int | None = None,
                 passes: int = 0) -> None:
        self.board = board
        self.points = list(board.blank)
        for place, stone in zip(board.inside, stones):
            if stone != ".":
                self.points[place] = _SIGNS.index(stone)
        self.turn = turn + 1
        self.ko = 0 if ko is None else board.inside[ko]
        self.passes = passes
        self.captures = [0, 0, 0]
        self._seen = [0] * len(self.points)
        self._stamp = 0

    def copy(self) -> Position:
        """The same position, which moves change apart from this one."""
        other = Position.__new__(Position)
        other.board, other.points = self.board, list(self.points)
        other.turn, other.ko, other.passes = self.turn, self.ko, self.passes
        other.captures = list(self.captures)
        other._seen, other._stamp = [0] * len(self.points), 0
        return other

    def stones(self) -> str:
        """The points row by row from the top, each ``.``, ``X`` or ``O``."""
        return "".join(_SIGNS[self.points[place]] for place in self.board.inside)

    def chain(self, start: int, enough: int = 1000) -> tuple[list[int], list[int]]:
        """The chain of the stone on ``start``, and its liberties. The search stops as soon
        as ``enough`` liberties are found, and the chain is then not whole."""
        points, near_of = self.points, self.board.near
        colour = points[start]
        self._stamp += 1
        seen, stamp = self._seen, self._stamp
        seen[start] = stamp
        chain: list[int] = [start]
        liberties: list[int] = []
        for stone in chain:                 # which grows as the chain is followed
            for near in near_of[stone]:
                if seen[near] != stamp:
                    seen[near] = stamp
                    what = points[near]
                    if what == EMPTY:
                        liberties.append(near)
                        if len(liberties) >= enough:
                            return chain, liberties
                    elif what == colour:
                        chain.append(near)
        return chain, liberties

    def allowed(self, place: int) -> bool:
        """Whether the rules let the colour to move put a stone on ``place``."""
        points = self.points
        if points[place] != EMPTY or place == self.ko:
            return False
        near_of = self.board.near[place]
        for near in near_of:
            if points[near] == EMPTY:
                return True
        mine = self.turn
        for near in near_of:
            what = points[near]
            if what == mine:
                if len(self.chain(near, 2)[1]) >= 2:    # a liberty is left to its chain
                    return True
            elif what != EDGE and len(self.chain(near, 2)[1]) == 1:
                return True                             # it takes the chain beside it
        return False

    def is_eye(self, place: int, colour: int) -> bool:
        """Whether the empty ``place`` is an eye of ``colour``: its neighbours are all
        ``colour``'s stones or the edge, and the other colour holds too few of its corners to
        break it (one at most, and none where a corner is off the board)."""
        points = self.points
        for near in self.board.near[place]:
            if points[near] != colour and points[near] != EDGE:
                return False
        theirs, held, at_edge = 3 - colour, 0, False
        for corner in self.board.corners[place]:
            what = points[corner]
            if what == theirs:
                held += 1
            elif what == EDGE:
                at_edge = True
        return held == 0 if at_edge else held <= 1

    def sensible(self, place: int) -> bool:
        """Whether a beginner would think of putting a stone on the empty ``place``: the
        rules allow it, it fills no eye of the mover's, and the stone does not stand there
        with one liberty for the other side to take."""
        points, mine = self.points, self.turn
        if place == self.ko:
            return False
        empty = 0
        for near in self.board.near[place]:
            if points[near] == EMPTY:
                empty += 1
        if empty >= 2:
            return True
        if not empty and self.is_eye(place, mine):
            return False
        return self.liberties_after(place) >= 2

    def liberties_after(self, place: int) -> int:
        """How many liberties the stone that the colour to move puts on ``place`` would
        have, the stones it takes counted as liberties; 3 stands for more."""
        points, mine = self.points, self.turn
        points[place] = mine
        liberties = len(self.chain(place, 3)[1])
        if liberties < 3:
            for near in self.board.near[place]:
                if points[near] == 3 - mine and not self.chain(near, 1)[1]:
                    liberties += len(self.chain(near)[0])
        points[place] = EMPTY
        return min(liberties, 3)

    def play(self, place: int) -> list[int]:
        """Put a stone of the colour to move on ``place``, which the rules allow, and take
        off what it captures. Return the places of the stones taken."""
        points, mine = self.points, self.turn
        theirs = 3 - mine
        points[place] = mine
        taken: list[int] = []
        for near in self.board.near[place]:
            if points[near] == theirs:
                chain, liberties = self.chain(near, 1)
                if not liberties:
                    for stone in chain:
                        points[stone] = EMPTY
                    taken += chain
        self.ko = 0
        if len(taken) == 1:
            chain, liberties = self.chain(place, 2)
            if len(chain) == 1 and len(liberties) == 1:
                self.ko = taken[0]          # one stone took one, and can be taken back
        self.captures[mine] += len(taken)
        self.turn, self.passes = theirs, 0
        return taken

    def pass_(self) -> None:
        """The colour to move passes."""
        self.turn, self.ko, self.passes = 3 - self.turn, 0, self.passes + 1

    def urgent(self, last: int) -> int:
        """The answer to the stone just put on ``last`` that cannot wait: take its chain if
        that has one liberty; else save a chain of one's own beside it that has one, by taking
        a chain round it or by running to where there are more liberties. 0 for none."""
        points, mine = self.points, self.turn
        if points[last] != 3 - mine:
            return 0
        liberties = self.chain(last, 2)[1]
        if len(liberties) == 1 and self.allowed(liberties[0]):
            return liberties[0]
        near_of = self.board.near
        for near in near_of[last]:
            if points[near] != mine:
                continue
            chain, liberties = self.chain(near, 2)
            if len(liberties) != 1:
                continue
            for stone in chain:
                for other in near_of[stone]:
                    if points[other] == 3 - mine:
                        theirs = self.chain(other, 2)[1]
                        if len(theirs) == 1 and self.allowed(theirs[0]):
                            return theirs[0]
            if self.allowed(liberties[0]) and self.liberties_after(liberties[0]) >= 2:
                return liberties[0]
        return 0

    def play_out(self, draws: Draws, limit: int, capture_win: int | None = None,
                 played: list[int] | None = None) -> None:
        """Play on to the end of the game, with moves drawn from ``draws``: until two passes
        in a row, ``limit`` moves, or, in capture-go, ``capture_win`` stones taken.

        A move is the answer that cannot wait (:meth:`urgent`), else any point a beginner
        would think of (:meth:`sensible`); a pass when there is none.

        :param played: a list that gets the place of each move, 0 for a pass.
        """
        points, board = self.points, self.board
        empties = [place for place in board.inside if points[place] == EMPTY]
        where = {place: index for index, place in enumerate(empties)}
        last = 0
        for _ in range(limit):
            if self.passes >= 2 or (capture_win is not None
                                    and max(self.captures) >= capture_win):
                break
            move = self.urgent(last) if last else 0
            if not move:
                count = len(empties)
                start = draws.below(count) if count else 0
                for step in range(count):
                    place = empties[(start + step) % count]
                    if self.sensible(place):
                        move = place
                        break
            if played is not None:
                played.append(move)
            last = move
            if not move:
                self.pass_()
                continue
            taken = self.play(move)
            index, tail = where.pop(move), empties.pop()
            if tail != move:
                empties[index] = tail
                where[tail] = index
            for stone in taken:
                where[stone] = len(empties)
                empties.append(stone)

    def owners(self) -> list[int]:
        """Who each place counts for as the board stands: the colour of its stone, or for an
        empty point the one colour whose stones its region touches, and EMPTY for neither."""
        points, near_of = self.points, self.board.near
        owners = list(points)
        self._stamp += 1
        seen, stamp = self._seen, self._stamp
        for start in self.board.inside:
            if points[start] != EMPTY or seen[start] == stamp:
                continue
            seen[start] = stamp
            region, touched = [start], 0
            for place in region:
                for near in near_of[place]:
                    what = points[near]
                    if what == EMPTY:
                        if seen[near] != stamp:
                            seen[near] = stamp
                            region.append(near)
                    elif what != EDGE:
                        touched |= what
            if touched in (BLACK, WHITE):
                for place in region:
                    owners[place] = touched
        return owners

    def lead(self, komi: float) -> float:
        """By how many points black leads as the board stands, the komi taken off."""
        owners = self.owners()
        return owners.count(BLACK) - owners.count(WHITE) - komi


def played_on(board: Points, stones: str, turn: int, games: int) -> list[tuple[int, int]]:
    """For each point, in the order of ``stones``: in how many of ``games`` games played on
    from the position it is black's at the end, and in how many white's. The games are
    drawn from the position alone, and the two colours start them in turn."""
    draws = Draws(mix(_SEED, crc32(stones.encode("ascii")), turn))
    black, white = [0] * len(stones), [0] * len(stones)
    for game in range(games):
        position = Position(board, stones, (turn + game) % 2)
        position.play_out(draws, MOVES_A_POINT * len(stones))
        owners = position.owners()
        for index, place in enumerate(board.inside):
            if owners[place] == BLACK:
                black[index] += 1
            elif owners[place] == WHITE:
                white[index] += 1
    return list(zip(black, white))


def in_doubt(board: Points, stones: str, turn: int, games: int = 40, sure: float = 0.9) -> int:
    """How many points are in doubt: the points that are not the same side's, or nobody's,
    at the end of ``sure`` of the games played on from the position. None is in doubt once
    the borders are closed and nothing is left to take."""
    doubtful = 0
    for black, white in played_on(board, stones, turn, games):
        doubtful += max(black, white, games - black - white) < sure * games
    return doubtful


# The count of a position is asked for several times as a game ends (by the bot that thinks
# of passing, by the question a pass is asked with, by the pass itself). It follows from the
# position alone, so the last few are kept: the same answer, sooner.
@lru_cache(maxsize=8)
def settled(board: Points, stones: str, turn: int, games: int = 100,
            sure: float = 2 / 3) -> str:
    """Who each point counts for at the end of a game: ``X``, ``O`` or ``.`` for neither, in
    the order of ``stones``.

    The position is played on ``games`` times, with draws that follow from the position
    alone. A chain whose points are the other colour's at the end of ``sure`` of those games
    or more is dead: it is taken off. Then each stone counts for its colour, and each empty
    point for the one colour whose stones its region touches. With no games, everything is
    counted as it stands.
    """
    if games:
        ends = played_on(board, stones, turn, games)
        lost = [0 if stone == "." else ends[index][stone == "X"]
                for index, stone in enumerate(stones)]
        standing = Position(board, stones, turn)
        dead: set[int] = set()
        seen: set[int] = set()
        for index, place in enumerate(board.inside):
            if stones[index] != "." and index not in seen:
                chain = [board.index[stone] for stone in standing.chain(place)[0]]
                seen.update(chain)
                if sum(lost[stone] for stone in chain) >= sure * games * len(chain):
                    dead.update(chain)
        stones = "".join("." if index in dead else stone for index, stone in enumerate(stones))
    owners = Position(board, stones, turn).owners()
    return "".join(_SIGNS[owners[place]] for place in board.inside)
