"""Entering a move with buttons: the picks that play each legal move, and the cursor.

A game says, for each legal move, the targets a participant picks to play it
(:meth:`~boardgames_gym.game.Game.pick_paths`). From them :func:`pick_tree` builds the tree of
what may be picked next; a :class:`Selection` is where a participant is in it: the cursor, the
picks so far, the choice the cycle buttons stopped on, the move that waits for its "sure?".
No game tracks a cursor: this module does it for all of them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..game import Board, Game, State
from ..render.layout import Layout
from .buttons import BACK, DIRECTIONS, NEXT, OPTION1, OPTIONS, PREVIOUS, SELECT


@dataclass(frozen=True)
class PickTree:
    """The moves that may be played now, by the picks that enter them.

    :ivar paths: each way to enter a move, as the targets picked in order, with its move.
    :ivar ranks: every target of the board with its place in reading order.
    """

    paths: dict[tuple[str, ...], str]
    ranks: dict[str, int]
    _following: dict[tuple[str, ...], tuple[str, ...]] = field(
        default_factory=dict, compare=False, repr=False)

    def targets(self, picked: tuple[str, ...]) -> tuple[str, ...]:
        """What may be picked after ``picked``, in reading order; nothing when no move
        starts that way."""
        if picked not in self._following:
            depth = len(picked)
            following = {path[depth] for path in self.paths
                         if len(path) > depth and path[:depth] == picked}
            self._following[picked] = tuple(sorted(following, key=self.ranks.__getitem__))
        return self._following[picked]

    def move(self, picked: tuple[str, ...]) -> str | None:
        """The move that ``picked`` plays, or None while it is not a whole move."""
        return self.paths.get(picked)


def reading_order(board: Board, layout: Layout) -> dict[str, int]:
    """Every target of ``board`` with its place in the order the cycle buttons go through
    them: the cells and tiles as they are read on the screen (top row first, left to right),
    a zone where its first cell is, then the choices as the board gives them."""
    spots = sorted(layout.spots, key=lambda spot: (spot.y, spot.x))
    ranks = {spot.id: 2 * place for place, spot in enumerate(spots)}
    for zone in board.zones:
        ranks[zone.id] = min(ranks[cell] for cell in zone.cells) + 1
    for place, choice in enumerate(board.choices):
        ranks[choice.id] = 2 * len(spots) + place
    return ranks


def pick_tree(game: Game, state: State, ranks: dict[str, int]) -> PickTree:
    """The tree of the picks that enter each legal move of ``state``.

    :raises ValueError: the game breaks a rule of picks: a pick names no target of the board,
        two moves are entered the same way, or one move's picks start another's.
    """
    paths: dict[tuple[str, ...], str] = {}
    for move in game.legal_moves(state):
        for path in game.pick_paths(state, move):
            path = tuple(path)
            unknown = [pick for pick in path if pick not in ranks]
            if not path or unknown:
                raise ValueError(f"{game.name}: move {move!r} is entered with {list(path)}, "
                                 f"which names no target of the board: {unknown}")
            if paths.get(path, move) != move:
                raise ValueError(f"{game.name}: moves {paths[path]!r} and {move!r} are both "
                                 f"entered with {list(path)}")
            paths[path] = move
    ordered = sorted(paths)
    for shorter, longer in zip(ordered, ordered[1:]):
        if longer[:len(shorter)] == shorter:
            raise ValueError(f"{game.name}: the picks of move {paths[shorter]!r}, "
                             f"{list(shorter)}, start those of {paths[longer]!r}, {list(longer)}")
    return PickTree(paths, ranks)


@dataclass
class Selection:
    """Where a participant is in entering a move.

    :ivar cursor: the cell or tile the cursor is on.
    :ivar picked: the targets picked so far.
    :ivar focus: the choice the cycle buttons stopped on, which select then picks.
    :ivar asking: the move entered that waits for its "sure?".
    """

    cursor: str
    picked: list[str] = field(default_factory=list)
    focus: str | None = None
    asking: str | None = None

    def obey(self, button: int, tree: PickTree, board: Board, layout: Layout, game: Game,
             state: State) -> tuple[str, str | None]:
        """Do what a press of ``button`` asks.

        :return: what happened, and the move it played if it played one. What happened is one
            of ``"cursor"`` (it moved), ``"cycle"`` (it jumped to a target), ``"pick"``,
            ``"unpick"``, ``"ask"`` (a move waits for its "sure?"), ``"cancel"`` (that move
            was taken back), ``"move"``, ``"illegal"`` (select on what cannot be picked),
            ``"ignored"`` (an option button with nothing to choose), or ``""`` (nothing).
        """
        if self.asking is not None:
            if button in (SELECT, OPTION1):
                move, self.asking = self.asking, None
                self.picked.clear()
                return "move", move
            self.asking = None
            self.picked.pop()
            return "cancel", None
        if button in DIRECTIONS:
            self.focus = None
            beyond = layout.neighbours[self.cursor][DIRECTIONS[button]]
            if beyond is None:
                return "", None
            self.cursor = beyond
            return "cursor", None
        if button in (PREVIOUS, NEXT):
            return self._cycle(1 if button == NEXT else -1, tree, board, layout), None
        if button == BACK:
            self.focus = None
            if not self.picked:
                return "", None
            self.picked.pop()
            return "unpick", None
        pickable = tree.targets(tuple(self.picked))
        if button == SELECT:
            target = self.focus or self.under_cursor(pickable, board)
            if target is None:
                return "illegal", None
        else:
            quick = by_option(pickable, board)
            if OPTIONS.index(button) >= len(quick):
                return "ignored", None
            target = quick[OPTIONS.index(button)]
        self.picked.append(target)
        self.focus = None
        move = tree.move(tuple(self.picked))
        if move is None:
            return "pick", None
        if game.confirm(state, move):
            self.asking = move
            return "ask", None
        self.picked.clear()
        return "move", move

    def under_cursor(self, pickable: tuple[str, ...], board: Board) -> str | None:
        """What select picks where the cursor is: its cell or tile, else a zone it is in."""
        if self.cursor in pickable:
            return self.cursor
        zones = {zone.id: zone.cells for zone in board.zones}
        return next((target for target in pickable
                     if self.cursor in zones.get(target, ())), None)

    def _cycle(self, step: int, tree: PickTree, board: Board, layout: Layout) -> str:
        """Jump to the pickable target after the current one (``step`` 1) or before it (-1),
        round and round."""
        pickable = tree.targets(tuple(self.picked))
        if not pickable:
            return ""
        current = self.focus or self.under_cursor(pickable, board)
        if current is None:
            place = 0 if step > 0 else len(pickable) - 1
        else:
            place = (pickable.index(current) + step) % len(pickable)
        target = pickable[place]
        zones = {zone.id: zone.cells for zone in board.zones}
        self.focus = None
        if target in zones:
            here = layout.spot(self.cursor)
            self.cursor = min(zones[target], key=lambda cell: (
                (layout.spot(cell).x - here.x) ** 2 + (layout.spot(cell).y - here.y) ** 2,
                zones[target].index(cell)))
        elif target in layout.neighbours:
            self.cursor = target
        else:
            self.focus = target
        return "cycle"


def by_option(pickable: tuple[str, ...], board: Board) -> list[str]:
    """What the option buttons pick now, the first button's target first: the choices that
    can be picked (the piece a pawn becomes); and when no choice can be, the tiles that can
    (a pass), so that a move off the board is one press away."""
    choices = {choice.id for choice in board.choices}
    quick = [target for target in pickable if target in choices]
    if not quick:
        tiles = {tile.id for tile in board.tiles}
        quick = [target for target in pickable if target in tiles]
    return quick[:len(OPTIONS)]


def middle(layout: Layout) -> str:
    """The cell nearest the middle of the board: where the cursor starts."""
    x, y = layout.centre
    cells = [spot for spot in layout.spots if spot.kind == "cell"]
    return min(cells, key=lambda spot: ((spot.x - x) ** 2 + (spot.y - y) ** 2, spot.y, spot.x)).id
