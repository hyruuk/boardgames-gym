"""Go's own bots: one that looks at the board, and one that plays games out.

Both think only of the moves a beginner would think of
(:meth:`~boardgames_gym.games.go.playout.Position.sensible`): no stone in an eye of their own,
and none that stands with one liberty for the other side to take. Both pass when no such
move is left, and when the other side has passed and the count is theirs: so a game ends.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from boardgames_gym.core.rng import Draws
from boardgames_gym.games.go.playout import (BLACK, EDGE, EMPTY, MOVES_A_POINT, Position,
                                             in_doubt)

if TYPE_CHECKING:
    from boardgames_gym.games.go import Go, State

#: How many playouts of a move weigh as much as all the games in which it came later.
_EQUIVALENT = 1000
#: Each move starts as if it had been tried this often and had won half the time.
_PRIOR = 8
#: A state gets moves of its own once it was reached this often.
_EXPAND = 4
#: Once the other side has passed, a bot whose games are worth less than this passes too.
_GIVES_UP = 0.08
#: What a game played out is worth to its winner, the rest being for the size of the lead:
#: so a bot that has won or lost keeps the points it can.
_FOR_THE_WIN = 0.85
#: A bot whose games are worth this or more passes first, when the count is its own and no
#: more points than a line of the board has, over :data:`_LINES_A_DOUBT`, are in doubt.
_SURE, _LINES_A_DOUBT = 0.85, 4


def _wins_the_count(game: Go, state: State) -> bool:
    """Whether the player to move wins if both sides pass from here on."""
    if game.capture_win is not None:
        return False
    area = game.apply(state, "pass").area or game.count(state)
    lead = area.count("X") - area.count("O") - game.komi
    return lead > 0 if state.turn == 0 else lead < 0


def _worth(position: Position, capture_win: int | None, komi: float) -> float:
    """What a game that is over is worth to black, from 0 to 1: most of it for the win, the
    rest for the size of the lead."""
    if capture_win is not None and max(position.captures) >= capture_win:
        return float(position.captures[BLACK] >= capture_win)
    lead = position.lead(komi)
    won = 1.0 if lead > 0 else 0.0 if lead < 0 else 0.5
    return _FOR_THE_WIN * won + (1.0 - _FOR_THE_WIN) * (0.5 + 0.5 * lead / (abs(lead) + 10.0))


def _sensible(position: Position) -> list[int]:
    """The places a beginner would think of for the colour to move, in the board's order."""
    points = position.points
    return [place for place in position.board.inside
            if points[place] == EMPTY and position.sensible(place)]


def _taken(position: Position, place: int) -> int:
    """How many stones the colour to move takes with a stone on ``place``."""
    points, theirs = position.points, 3 - position.turn
    stones: set[int] = set()
    for near in position.board.near[place]:
        if points[near] == theirs and near not in stones:
            chain, liberties = position.chain(near, 2)
            if len(liberties) == 1:
                stones.update(chain)
    return len(stones)


class EasyBot:
    """Looks at the board as a beginner does, one move ahead: it takes what it can take,
    saves a chain of its own that is about to be taken, threatens a chain of the other
    side's, and otherwise plays near the stones that are there. It puts no stone where only
    its own stones reach: that point is its own already.

    When the other side has passed, it passes too unless there is a stone to take or to
    save: the other side says when the game is over.
    """

    def choose(self, game: Go, state: State, seed: int) -> str:
        position = game.position(state)
        owners = position.owners()
        places = [place for place in _sensible(position) if owners[place] != position.turn]
        if not places:
            return "pass"
        scored = [(place, self._worth(position, place)) for place in places]
        highest = max(worth for _, worth in scored)
        if state.passes and highest < 8:
            return "pass"
        return game.point(Draws(seed).choice([place for place, worth in scored
                                              if worth == highest]))

    @staticmethod
    def _worth(position: Position, place: int) -> int:
        """What a stone on ``place`` is worth: ten for each stone it takes, eight for each
        stone of a chain it saves, two for each stone it leaves with one liberty, and one for
        standing beside a stone."""
        points, mine = position.points, position.turn
        worth = 10 * _taken(position, place)
        beside = False
        seen: set[int] = set()
        for near in position.board.near[place]:
            what = points[near]
            if what in (EMPTY, EDGE) or near in seen:
                continue
            beside = True
            chain, liberties = position.chain(near, 3)
            seen.update(chain)
            if what == mine and len(liberties) == 1:
                worth += 8 * len(chain)
            elif what != mine and len(liberties) == 2:
                worth += 2 * len(chain)
        return worth + beside


class _Node:
    """A position the search has reached: its moves, and how each has gone so far, in the
    games that started with it and in all the games in which it came later."""

    __slots__ = ("position", "moves", "visits", "wins", "later", "later_wins", "reached",
                 "children")

    def __init__(self, position: Position, last: int, capture_win: int | None,
                 draws: Draws) -> None:
        self.position = position
        over = position.passes >= 2 or (capture_win is not None
                                        and max(position.captures) >= capture_win)
        # In a drawn order, so that no corner of the board is tried first.
        self.moves = [] if over else draws.shuffled(_sensible(position)) or [0]
        urgent = position.urgent(last) if last else 0
        self.visits, self.wins = [], []
        for move in self.moves:
            # What a beginner sees first counts as games already won.
            bonus = 12 if move and move == urgent else (
                6 if move and _taken(position, move) else 0)
            self.visits.append(_PRIOR + bonus)
            self.wins.append(_PRIOR / 2 + bonus)
        self.later, self.later_wins = [0] * len(self.moves), [0.0] * len(self.moves)
        self.reached = [0] * len(self.moves)
        self.children: list[_Node | None] = [None] * len(self.moves)

    def best(self) -> int:
        """The move to try now, by its place in ``moves``: the one that has gone best, the
        games in which it came later counting the more the less it was tried itself."""
        visits, wins, later, later_wins = self.visits, self.wins, self.later, self.later_wins
        best, highest = 0, -1.0
        for index in range(len(visits)):
            tried, also = visits[index], later[index]
            value = wins[index] / tried
            if also:
                weight = also / (also + tried + tried * also / _EQUIVALENT)
                value += weight * (later_wins[index] / also - value)
            if value > highest:
                best, highest = index, value
        return best


class SearchBot:
    """Plays ``playouts`` games out from where it is, more of them down the moves that go
    well, and plays the move it tried most. A game is played out to its end with a
    beginner's moves (:meth:`~boardgames_gym.games.go.playout.Position.play_out`), and every
    move of it says something about the same move played earlier.

    It passes when the other side has passed and the count is its own, or when it then
    wins next to none of its games. It passes first when it is sure to win, the count is its
    own and next to no point of the board is in doubt: so a game that is settled ends.

    :param playouts: how many games it plays out, from 1.
    :raises ValueError: ``playouts`` is not a whole number from 1 to 100000.
    """

    #: A search can take longer than a tick: the env asks for its move in another process.
    slow = True

    def __init__(self, game: Go, playouts: int = 200) -> None:
        if (isinstance(playouts, bool) or not isinstance(playouts, int)
                or not 1 <= playouts <= 100_000):
            raise ValueError(f"mcts playouts {playouts!r}: a whole number from 1 to 100000")
        self.playouts = playouts

    def choose(self, game: Go, state: State, seed: int) -> str:
        draws = Draws(seed)
        root = _Node(game.position(state), 0, game.capture_win, draws)
        if root.moves == [0] or (state.passes and _wins_the_count(game, state)):
            return "pass"
        limit = MOVES_A_POINT * game.size * game.size
        for _ in range(self.playouts):
            self._play_one(root, draws, limit, game.capture_win, game.komi)
        best = max(range(len(root.moves)),
                   key=lambda index: (root.visits[index], root.wins[index], -index))
        worth = root.wins[best] / root.visits[best]
        if state.passes:
            return "pass" if worth < _GIVES_UP else game.point(root.moves[best])
        if (worth >= _SURE and game.capture_win is None
                and in_doubt(root.position.board, state.stones, state.turn)
                <= game.size // _LINES_A_DOUBT and _wins_the_count(game, state)):
            return "pass"
        return game.point(root.moves[best])

    @staticmethod
    def _play_one(root: _Node, draws: Draws, limit: int, capture_win: int | None,
                  komi: float) -> None:
        """Go down the tree by the moves that have gone best, play the game out from where
        the tree ends, and say how it went to every state on the way."""
        node = root
        path: list[tuple[_Node, int]] = []
        played: list[int] = []
        while True:
            position = node.position
            if not node.moves:                  # the game is over here
                break
            index = node.best()
            move = node.moves[index]
            path.append((node, index))
            played.append(move)
            child = node.children[index]
            if child is not None:
                node = child
                continue
            position = position.copy()
            if move:
                position.play(move)
            else:
                position.pass_()
            node.reached[index] += 1
            if node.reached[index] >= _EXPAND:
                node.children[index] = _Node(position.copy(), move, capture_win, draws)
            position.play_out(draws, limit, capture_win, played)
            break
        for_black = _worth(position, capture_win, komi)
        # Who played first on each place, from a state of the path onwards.
        first: dict[int, int] = {}
        colour = root.position.turn if len(played) % 2 else 3 - root.position.turn
        for place in reversed(played[len(path):]):
            first[place] = colour
            colour = 3 - colour
        for node, index in reversed(path):
            mover = node.position.turn
            won = for_black if mover == BLACK else 1.0 - for_black
            node.visits[index] += 1
            node.wins[index] += won
            first[node.moves[index]] = mover
            later, later_wins = node.later, node.later_wins
            for other, move in enumerate(node.moves):
                if first.get(move) == mover:
                    later[other] += 1
                    later_wins[other] += won
