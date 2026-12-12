"""Where a board's cells and tiles are in the frame, and where the cursor goes from each.

The board is centred on the fixation point, as tall as five sixths of the frame at most and as
wide as the strip under it at most; the strip holds the words (whose move it is, a question),
the options, and the tiles. A board turned for a player is
turned here, so that the cursor's directions are the ones the participant sees.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..game import Board, Game

#: The frame every env draws by default, in pixels: the canvas of the rigs it is shown on.
FRAME_SIZE = (1024, 768)
#: The cursor's directions, each as a step in the frame (x to the right, y down).
STEPS = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}


@dataclass(frozen=True)
class Spot:
    """A cell or a tile in the frame.

    :ivar kind: ``"cell"`` or ``"tile"``.
    :ivar x: its centre in the frame, in pixels from the left.
    :ivar y: its centre, in pixels from the top.
    :ivar column: a cell's place on the board, in cells from the left, as the game gave it.
    :ivar row: a cell's place on the board, in cells from the top.
    :ivar label: what is written on a tile.
    :ivar mark: a cell's decoration.
    """

    id: str
    kind: str
    x: int
    y: int
    column: float = 0.0
    row: float = 0.0
    label: str = ""
    mark: str = ""


@dataclass(frozen=True)
class Layout:
    """A board in a frame.

    :ivar size: the frame's width and height.
    :ivar unit: pixels from a cell to the next.
    :ivar board: the board's box: left, top, width, height.
    :ivar centre: the middle of the board's square: where the fixation cross is.
    :ivar strip: the strip's box: left, top, width, height.
    :ivar tile: a tile's width and height.
    :ivar spots: the cells, then the tiles.
    :ivar neighbours: for each spot's id, the id the cursor goes to in each direction, or None.
    """

    size: tuple[int, int]
    unit: int
    board: tuple[int, int, int, int]
    centre: tuple[int, int]
    strip: tuple[int, int, int, int]
    tile: tuple[int, int]
    spots: tuple[Spot, ...]
    neighbours: dict[str, dict[str, str | None]]

    def spot(self, target: str) -> Spot:
        """The spot whose id is ``target``."""
        return self._by_id[target]

    def __post_init__(self) -> None:
        object.__setattr__(self, "_by_id", {spot.id: spot for spot in self.spots})


def make_layout(game: Game, board: Board, size: tuple[int, int] = FRAME_SIZE,
                flipped: bool = False) -> Layout:
    """Lay ``board`` out in a frame of ``size``, turned half a turn if ``flipped``."""
    width, height = size
    side = round(height * 5 / 6)
    top = round(height / 24)
    centre = (width // 2, top + side // 2)
    strip = (round(width / 32), round(height * 57 / 64), width - 2 * round(width / 32),
             round(height * 3 / 32))
    xs = [cell.x for cell in board.cells]
    ys = [cell.y for cell in board.cells]
    columns, rows = max(xs) - min(xs) + 1, max(ys) - min(ys) + 1
    # As tall as the square, and as wide as the strip under it: a wide board is not kept small.
    unit = int(min(strip[2] / columns, side / rows))
    left = centre[0] - columns * unit / 2
    upper = centre[1] - rows * unit / 2
    spots = []
    for cell in board.cells:
        column, row = cell.x - min(xs), cell.y - min(ys)
        if flipped:
            column, row = columns - 1 - column, rows - 1 - row
        spots.append(Spot(cell.id, "cell", round(left + (column + 0.5) * unit),
                          round(upper + (row + 0.5) * unit), cell.x, cell.y, mark=cell.mark))
    tile = (round(width * 0.14), strip[3] - round(height / 48))
    for place, tile_of_board in enumerate(board.tiles):
        from_right = len(board.tiles) - place - 0.5
        spots.append(Spot(tile_of_board.id, "tile",
                          round(strip[0] + strip[2] - from_right * (tile[0] + 8)),
                          strip[1] + strip[3] // 2, label=tile_of_board.label))
    box = (round(left), round(upper), round(columns * unit), round(rows * unit))
    return Layout(size, unit, box, centre, strip, tile, tuple(spots),
                  _neighbours(game, board, tuple(spots), flipped))


def _neighbours(game: Game, board: Board, spots: tuple[Spot, ...],
                flipped: bool) -> dict[str, dict[str, str | None]]:
    """Where the cursor goes from each spot: where the game says, else where the geometry
    does (:func:`_step`)."""
    seen_as = {"up": "down", "down": "up", "left": "right", "right": "left"}
    neighbours = {}
    for spot in spots:
        neighbours[spot.id] = {}
        for direction in STEPS:
            # A game speaks of its board as it gave it; a participant of the board as turned.
            asked = seen_as[direction] if flipped else direction
            chosen = game.neighbour(board, spot.id, asked)
            if chosen is None:
                chosen = _step(spot, spots, direction)
            neighbours[spot.id][direction] = chosen
    return neighbours


def _step(spot: Spot, spots: tuple[Spot, ...], direction: str) -> str | None:
    """Where the cursor goes from ``spot`` by the geometry alone, or None when it stays.

    From a cell: to the nearest cell within 45 degrees of the direction; and down from a
    cell with none below it, to the nearest tile. From a tile: left and right to the next
    tile, up to the nearest cell. So the cursor leaves the board for the tiles under it only
    downwards, from its bottom edge.
    """
    step_x, step_y = STEPS[direction]
    cells = [other for other in spots if other.kind == "cell"]
    tiles = [other for other in spots if other.kind == "tile"]

    def distance(other: Spot) -> tuple[float, int, int, str]:
        return (math.hypot(other.x - spot.x, other.y - spot.y), other.y, other.x, other.id)

    if spot.kind == "tile":
        if direction == "up":
            return min(cells, key=distance).id
        beside = [other for other in tiles if (other.x - spot.x) * step_x > 0]
        return min(beside, key=distance).id if beside else None
    ahead = []
    for other in cells:
        along = (other.x - spot.x) * step_x + (other.y - spot.y) * step_y
        across = abs((other.x - spot.x) * step_y - (other.y - spot.y) * step_x)
        if along > 0 and across <= along:
            ahead.append(other)
    if ahead:
        return min(ahead, key=distance).id
    if direction == "down" and tiles:
        return min(tiles, key=distance).id
    return None
