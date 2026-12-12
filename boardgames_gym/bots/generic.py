"""The bots that play any game: they need nothing of a game but its interface.

``random`` plays any legal move. ``greedy`` looks one move ahead, ``alphabeta`` several, and
``mcts`` plays games out at random to weigh its moves; the first two rank states with the
game's own evaluation (:meth:`boardgames_gym.game.Game.evaluate`) when it has one, and by who
has won otherwise. All four are for games of two players in which one's gain is the other's
loss, with or without dice.

A bot's answer follows from the state and the seed alone: the same two give the same move in
any process, on any computer.
"""

from __future__ import annotations

import math

from ..core.rng import Draws
from ..game import CHANCE, Game, State

#: What a won game is worth, more than any evaluation; a win found sooner is worth more.
_WIN = 1_000_000.0


def _worth(game: Game, state: State, player: int, ply: int) -> float | None:
    """What ``state`` is worth to ``player`` when the game is over in it, a win reached in
    fewer moves being worth more; None while it is played."""
    result = game.result(state)
    if result is None:
        return None
    if result.winner is None:
        return 0.0
    return (_WIN - ply) if result.winner == player else -(_WIN - ply)


def _judged(game: Game, state: State, player: int) -> float:
    """What a state that is still played is worth to ``player``: the game's evaluation, or
    nothing either way when it has none."""
    try:
        return game.evaluate(state, player)
    except NotImplementedError:
        return 0.0


def _best(scored: list[tuple[str, float]], seed: int) -> str:
    """One of the moves with the highest score, drawn among them from ``seed``."""
    highest = max(score for _, score in scored)
    return Draws(seed).choice([move for move, score in scored if score >= highest - 1e-9])


class RandomBot:
    """Plays any legal move, each as likely as the others."""

    def choose(self, game: Game, state: State, seed: int) -> str:
        return Draws(seed).choice(game.legal_moves(state))


class GreedyBot:
    """Looks one move ahead: it wins at once when it can, and otherwise plays the move that
    leaves the state the game's evaluation likes best."""

    def choose(self, game: Game, state: State, seed: int) -> str:
        player = game.to_move(state)
        scored = []
        for move in game.legal_moves(state):
            after = game.apply(state, move)
            worth = _worth(game, after, player, 1)
            scored.append((move, _judged(game, after, player) if worth is None else worth))
        return _best(scored, seed)


class AlphaBetaBot:
    """Looks ``depth`` moves ahead, each side playing its best, and plays the move that leads
    to the best state it can be sure of. Moves that are drawn are weighed by their chances.

    :param depth: how many moves ahead, from 1.
    :raises ValueError: ``depth`` is not a whole number from 1 to 12.
    """

    #: A search can take longer than a tick: the env asks for its move in another process.
    slow = True

    def __init__(self, game: Game, depth: int = 2) -> None:
        if isinstance(depth, bool) or not isinstance(depth, int) or not 1 <= depth <= 12:
            raise ValueError(f"alphabeta depth {depth!r}: a whole number from 1 to 12")
        self.depth = depth

    def choose(self, game: Game, state: State, seed: int) -> str:
        player = game.to_move(state)
        scored = [(move, self._value(game, game.apply(state, move), player, self.depth - 1, 1,
                                     -math.inf, math.inf))
                  for move in game.legal_moves(state)]
        return _best(scored, seed)

    def _value(self, game: Game, state: State, player: int, depth: int, ply: int,
               low: float, high: float) -> float:
        """What ``state`` is worth to ``player`` with ``depth`` more moves looked at; a value
        outside ``low`` to ``high`` is only known to be outside."""
        worth = _worth(game, state, player, ply)
        if worth is not None:
            return worth
        mover = game.to_move(state)
        if mover == CHANCE:
            outcomes = game.chance_outcomes(state)
            total = sum(weight for _, weight in outcomes)
            return sum(weight * self._value(game, game.apply(state, move), player, depth, ply,
                                            -math.inf, math.inf)
                       for move, weight in outcomes) / total
        if depth == 0:
            return _judged(game, state, player)
        ours = mover == player
        best = -math.inf if ours else math.inf
        for move in game.legal_moves(state):
            value = self._value(game, game.apply(state, move), player, depth - 1, ply + 1,
                                low, high)
            if ours:
                best, low = max(best, value), max(low, value)
            else:
                best, high = min(best, value), min(high, value)
            if low >= high:
                break
        return best


class _Node:
    """A state met by the search of :class:`MctsBot`: how often, and how well it went."""

    __slots__ = ("state", "mover", "untried", "children", "visits", "wins")

    def __init__(self, game: Game, state: State) -> None:
        self.state, self.mover = state, game.to_move(state)
        self.untried = list(reversed(game.legal_moves(state)))
        self.children: dict[str, _Node] = {}
        self.visits, self.wins = 0, 0.0


class MctsBot:
    """Plays ``playouts`` games out at random from where it is, more of them down the moves
    that go well (UCT), and plays the move it tried most.

    A game that is long to play out (chess) is played for ``plies`` moves only, and the
    game's evaluation says how it stands then: half a win when it favours neither side,
    nearer a whole one the more it favours the bot.

    :param playouts: how many games it plays out, from 1.
    :param plies: how many moves it plays a game out for at most; None for to its end.
    :raises ValueError: ``playouts`` is not a whole number from 1 to 100000, or ``plies``
        not one from 1 to 10000.
    """

    slow = True

    def __init__(self, game: Game, playouts: int = 50, plies: int | None = None) -> None:
        if (isinstance(playouts, bool) or not isinstance(playouts, int)
                or not 1 <= playouts <= 100_000):
            raise ValueError(f"mcts playouts {playouts!r}: a whole number from 1 to 100000")
        if plies is not None and (isinstance(plies, bool) or not isinstance(plies, int)
                                  or not 1 <= plies <= 10_000):
            raise ValueError(f"mcts plies {plies!r}: a whole number from 1 to 10000")
        self.playouts, self.plies = playouts, plies

    def choose(self, game: Game, state: State, seed: int) -> str:
        draws, player = Draws(seed), game.to_move(state)
        root = _Node(game, state)
        for _ in range(self.playouts):
            path = self._descend(game, root, draws)
            score = self._play_out(game, path[-1].state, player, draws)
            for node in path:
                node.visits += 1
                node.wins += score
        moves = game.legal_moves(state)
        return max(moves, key=lambda move: (root.children[move].visits if move in root.children
                                            else 0, -moves.index(move)))

    def _descend(self, game: Game, root: _Node, draws: Draws) -> list[_Node]:
        """Go down the tree by the moves that have gone best so far, to a state not met yet."""
        path, node = [root], root
        while node.mover is not None:
            if node.mover == CHANCE:
                outcomes = game.chance_outcomes(node.state)
                move = outcomes[draws.weighted([weight for _, weight in outcomes])][0]
            elif node.untried:
                move = node.untried.pop()
            else:
                move = self._most_promising(node, root.mover)
            fresh = move not in node.children
            if fresh:
                node.children[move] = _Node(game, game.apply(node.state, move))
            node = node.children[move]
            path.append(node)
            if fresh:
                break
        return path

    @staticmethod
    def _most_promising(node: _Node, player: int) -> str:
        """The move of ``node`` to try again: the one that went best for whoever moves there,
        with a bonus for the ones tried least."""
        ours = node.mover == player

        def promise(move: str) -> float:
            child = node.children[move]
            rate = child.wins / child.visits
            return (rate if ours else 1.0 - rate) + 1.4 * math.sqrt(
                math.log(node.visits) / child.visits)
        return max(node.children, key=promise)

    def _play_out(self, game: Game, state: State, player: int, draws: Draws) -> float:
        """Play ``state`` out with random moves, to the end or for ``plies`` moves; 1 for a
        win of ``player``'s, 0.5 for a draw, 0 for a loss, and in between for a game that is
        not over, by the game's evaluation."""
        plies = game.max_plies if self.plies is None else self.plies
        for ply in range(plies + 1):
            result = game.result(state)
            if result is not None:
                return 0.5 if result.winner is None else float(result.winner == player)
            if ply == plies:
                break
            if game.to_move(state) == CHANCE:
                outcomes = game.chance_outcomes(state)
                move = outcomes[draws.weighted([weight for _, weight in outcomes])][0]
            else:
                move = draws.choice(game.legal_moves(state))
            state = game.apply(state, move)
        worth = _judged(game, state, player)
        return 0.5 + 0.5 * worth / (1.0 + abs(worth))
