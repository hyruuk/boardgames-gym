"""How a scene is drawn: off screen, with pygame's surfaces, into an array of RGB bytes.

Nothing here opens a window, and nothing reads a clock: a frame follows from its scene alone.
The cursor, the picks, the hints and the candidates are told apart by their shapes and their
lightness first, so that they read the same without colour vision.
"""

from __future__ import annotations

import math

import numpy as np
import pygame

from ..game import sprite_file
from .fonts import Fonts
from .layout import Spot
from .scene import Scene
from .shapes import SMOOTH, Patches, Pen, circle, line, polygon, rect, smooth, solid

BACKGROUND = (34, 36, 40)
TEXT = (238, 240, 244)
DIM_TEXT = (160, 166, 176)
#: What a tile and a banner are filled and edged with.
PANEL, PANEL_EDGE = (52, 55, 62), (104, 110, 122)
#: The darkest lines: outlines, and the words on a light badge.
INK = (20, 21, 24)
#: Cool squares, on which pieces of warm colours stand out, the light ones and the dark.
LIGHT_SQUARE, DARK_SQUARE = (222, 227, 230), (140, 162, 173)
GRID_FILL, GRID_LINE = (228, 216, 192), (166, 150, 122)
LINES_FILL, LINES_LINE = (222, 184, 106), (62, 44, 24)
#: The colours of marks, from Okabe and Ito's palette for every kind of colour vision.
LAST_MOVE = (86, 180, 233)
PICKED = (240, 228, 66)
CANDIDATE = (236, 164, 20)
BLOCKED = (150, 44, 30)
CURSOR = (255, 255, 255)
#: A hint is a shade over what is there, this solid.
HINT = (0, 0, 0, 76)
#: What a disc, a stone or a letter may be coloured.
PIECE_COLOURS = {"black": (24, 24, 24), "white": (244, 244, 244), "red": (213, 94, 0),
                 "yellow": (240, 228, 66), "blue": (0, 114, 178), "green": (0, 158, 115)}
#: The painters a piece code may name, each with the part of a cell its piece fills (for a
#: disc and a stone, its radius; for a sprite, its side).
PAINTERS = {"disc": 0.40, "stone": 0.47, "letter": 0.0, "sprite": 0.94}


def check_painter(painter: str, game: str = "") -> None:
    """Refuse a piece code's painter that nothing here can draw.

    :param game: the registered game whose piece it is, to find a sprite's picture.
    :raises ValueError: its kind is none of :data:`PAINTERS`, its colour none of
        :data:`PIECE_COLOURS`, or its sprite's picture is not there.
    """
    kind, _, rest = painter.partition(":")
    if kind not in PAINTERS:
        raise ValueError(f"painter {painter!r}: its kind is one of {list(PAINTERS)}")
    if kind == "sprite":
        if not rest or "/" in rest:
            raise ValueError(f"painter {painter!r}: 'sprite:NAME', for the picture NAME.png "
                             f"of the game's sprites folder")
        if game and not sprite_file(game, rest).is_file():
            raise ValueError(f"painter {painter!r}: no picture {sprite_file(game, rest)}")
    elif kind == "letter":
        letter, _, colour = rest.partition(":")
        if not letter or (colour and colour not in PIECE_COLOURS):
            raise ValueError(f"painter {painter!r}: 'letter:K' or 'letter:K:white', the colour "
                             f"one of {list(PIECE_COLOURS)}")
    elif rest not in PIECE_COLOURS:
        raise ValueError(f"painter {painter!r}: its colour is one of {list(PIECE_COLOURS)}")


class Painter:
    """Draws scenes. It keeps the fonts, the patches and the pictures it has made, and the
    last board it drew, since a board stays the same from frame to frame."""

    def __init__(self) -> None:
        self._fonts = Fonts()
        self._patches = Patches()
        self._pictures: dict[tuple, pygame.Surface] = {}
        self._board_of: tuple | None = None
        self._board: pygame.Surface | None = None

    def frame(self, scene: Scene) -> np.ndarray:
        """``scene`` as ``(height, width, 3)`` RGB bytes, read-only."""
        if scene.overlay == "fixation":
            surface = pygame.Surface(scene.size)
            surface.fill(BACKGROUND)
            self._cross(surface, scene)
        else:
            surface = self._board_layer(scene).copy()
            pen = Pen(surface, self._patches, self._fonts)
            self._marks_under(pen, scene)
            self._pieces(pen, scene)
            self._tiles(pen, scene)
            self._marks_over(pen, scene)
            self._strip(pen, scene)
        width, height = scene.size
        return np.frombuffer(pygame.image.tobytes(surface, "RGB"), np.uint8).reshape(
            height, width, 3)

    # ---- the parts of a frame ----------------------------------------------------------

    def _cross(self, surface: pygame.Surface, scene: Scene) -> None:
        arm, thick = round(scene.size[1] / 40), max(round(scene.size[1] / 192), 2)
        x, y = scene.centre
        pygame.draw.rect(surface, TEXT, (x - arm, y - thick // 2, 2 * arm, thick))
        pygame.draw.rect(surface, TEXT, (x - thick // 2, y - arm, thick, 2 * arm))

    def _board_layer(self, scene: Scene) -> pygame.Surface:
        key = (scene.size, scene.style, scene.unit, scene.board, scene.spots, scene.edges)
        if key != self._board_of:
            layer = pygame.Surface(scene.size)
            layer.fill(BACKGROUND)
            pen = Pen(layer, self._patches, self._fonts)
            if scene.style != "hex":
                left, top, width, height = scene.board
                pen.picture(_shadow(scene.board, scene.unit // 2),
                            (left + width / 2, top + height / 2 + scene.unit // 14))
            getattr(self, f"_board_of_{scene.style}")(pen, scene)
            self._board_of, self._board = key, layer
        return self._board

    def _board_of_squares(self, pen: Pen, scene: Scene) -> None:
        pen.draw(rect(DARK_SQUARE, scene.board))
        for spot in _cells(scene):
            if (round(spot.column) + round(spot.row)) % 2 == 0:
                pen.draw(_cell(LIGHT_SQUARE, spot, scene))

    def _board_of_grid(self, pen: Pen, scene: Scene) -> None:
        pen.draw(rect(GRID_LINE, scene.board, radius=scene.unit * 0.06))
        for spot in _cells(scene):
            pen.draw(_cell(GRID_FILL, spot, scene))

    def _board_of_lines(self, pen: Pen, scene: Scene) -> None:
        pen.draw(rect(LINES_FILL, scene.board, radius=scene.unit * 0.08))
        width = max(scene.unit / 26, 1.5)
        cells = _cells(scene)
        by_id = {spot.id: spot for spot in cells}
        joined = [(by_id[one], by_id[other]) for one, other in scene.edges]
        if not joined:
            for along in ("row", "column"):
                for row_or_column in sorted({getattr(spot, along) for spot in cells}):
                    on_it = sorted((spot for spot in cells
                                    if getattr(spot, along) == row_or_column),
                                   key=lambda spot: (spot.x, spot.y))
                    joined.append((on_it[0], on_it[-1]))
        for one, other in joined:
            # Half a line's width further, so that the lines meet squarely at the corners.
            length = math.hypot(other.x - one.x, other.y - one.y) or 1.0
            along = ((other.x - one.x) / length * width / 2, (other.y - one.y) / length * width / 2)
            pen.draw(line(LINES_LINE, (one.x - along[0], one.y - along[1]),
                          (other.x + along[0], other.y + along[1]), width))
        for spot in cells:
            if spot.mark == "star":
                pen.draw(circle(LINES_LINE, (spot.x, spot.y), max(scene.unit * 0.085, 3)))

    def _board_of_hex(self, pen: Pen, scene: Scene) -> None:
        for spot in _cells(scene):
            pen.draw(polygon(GRID_LINE, _hexagon(spot, scene.unit / math.sqrt(3))),
                     _cell(GRID_FILL, spot, scene))

    def _marks_under(self, pen: Pen, scene: Scene) -> None:
        """Under the pieces, on a board of cells: the last move's cells and the picked ones,
        tinted."""
        if scene.style == "lines":
            return
        for cells, tint in ((scene.last_move, (*LAST_MOVE, 105)), (scene.picked, (*PICKED, 150))):
            for spot in _named(scene, cells):
                if spot.kind == "cell":
                    pen.draw(_cell(tint, spot, scene))

    def _pieces(self, pen: Pen, scene: Scene) -> None:
        spots = {spot.id: spot for spot in scene.spots}
        for target, painter, count in scene.pieces:
            spot = spots[target]
            kind, _, rest = painter.partition(":")
            if kind == "sprite":
                pen.picture(self._sprite(rest, round(scene.unit * PAINTERS[kind])),
                            (spot.x, spot.y))
            elif kind == "letter":
                letter, _, colour = rest.partition(":")
                pen.write(letter, (spot.x, spot.y), round(scene.unit * 0.6),
                          PIECE_COLOURS[colour or "black"], bold=True)
            else:
                pen.picture(self._ball(rest, round(scene.unit * PAINTERS[kind] * SMOOTH)),
                            (spot.x, spot.y))
            if count > 1:
                where = (spot.x + scene.unit * 0.27, spot.y + scene.unit * 0.27)
                pen.draw(circle(INK, where, scene.unit * 0.17),
                         circle(CANDIDATE, where, scene.unit * 0.15))
                pen.write(str(count), where, round(scene.unit * 0.22), INK, bold=True)

    def _marks_over(self, pen: Pen, scene: Scene) -> None:
        """Over the pieces: the last move and the picks on a board of lines, the hints, what
        a problem points at, the candidates, then the cursor."""
        unit = scene.unit
        standing = {target: painter for target, painter, _ in scene.pieces}
        if scene.style == "lines":
            for spot in _named(scene, scene.last_move):
                if spot.kind == "cell":
                    # A small ring: light on a dark stone, dark on a light one and on wood.
                    dark = spot.id in standing and sum(_fill_of(standing[spot.id])) < 384
                    pen.draw(circle((236, 236, 236) if dark else (40, 40, 40),
                                    (spot.x, spot.y), unit * 0.2, unit * 0.055))
            for spot in _named(scene, scene.picked):
                if spot.kind == "cell":
                    pen.draw(circle(INK, (spot.x, spot.y), unit * 0.5, unit * 0.1),
                             circle(PICKED, (spot.x, spot.y), unit * 0.48, unit * 0.06))
        spots = {spot.id: spot for spot in scene.spots}
        for cell, painter in scene.counted:
            # A small piece of the side the cell counts for, on the point or on the stone.
            kind, _, rest = painter.partition(":")
            spot = spots[cell]
            if kind == "sprite":
                pen.picture(self._sprite(rest, round(unit * 0.4)), (spot.x, spot.y))
            elif kind == "letter":
                letter, _, colour = rest.partition(":")
                pen.write(letter, (spot.x, spot.y), round(unit * 0.3),
                          PIECE_COLOURS[colour or "black"], bold=True)
            else:
                pen.picture(self._ball(rest, round(unit * 0.15 * SMOOTH)), (spot.x, spot.y))
        for spot in _named(scene, scene.targets):
            if spot.kind != "cell":
                continue
            if spot.id in standing:     # something to take: a ring round it
                pen.draw(circle(HINT, (spot.x, spot.y), unit * 0.47, unit * 0.07))
            else:                       # somewhere to go: a dot
                pen.draw(circle(HINT, (spot.x, spot.y), unit * 0.14))
        for spot in _named(scene, scene.blocked):
            if spot.kind == "cell":
                reach, thick = unit * 0.13, max(unit * 0.055, 2)
                pen.draw(*(line(BLOCKED, (spot.x - reach, spot.y - slant * reach),
                                (spot.x + reach, spot.y + slant * reach), thick)
                           for slant in (1, -1)))
        for spot in _named(scene, scene.pointed):
            if spot.kind == "cell":
                pen.draw(circle(INK, (spot.x, spot.y), unit * 0.4, unit * 0.14),
                         circle(CANDIDATE, (spot.x, spot.y), unit * 0.38, unit * 0.1))
        corners: dict[tuple[int, int], set[tuple[int, int]]] = {}
        for kind, cells, label in scene.marks:
            ends = _named(scene, cells)
            if not ends:
                continue
            where, radius = (ends[-1].x, ends[-1].y), 0.3
            if kind == "arrow" and len(ends) == 2:
                _arrow(pen, ends[0], ends[1], unit)
                where = _label_place(ends[0], ends[1], unit, corners)
                radius = 0.2
            if label or kind != "arrow":    # an arrow with no name needs no badge
                pen.draw(circle(INK, where, unit * radius + max(unit * 0.03, 1.5)),
                         circle(CANDIDATE, where, unit * radius))
            if label:
                pen.write(label, where, round(unit * radius * 1.35), INK, bold=True)
        if scene.cursor is not None:
            spot = _named(scene, (scene.cursor,))[0]
            thick = _cursor_thickness(unit)
            if spot.kind == "tile":
                box = pygame.Rect(_tile_box(spot, scene)).inflate(2 * thick + 4, 2 * thick + 4)
                _ring(pen, tuple(box), box.height / 2, thick)
            elif scene.style in ("lines", "hex"):
                pen.draw(circle(INK, (spot.x, spot.y), unit * 0.5, thick + 2),
                         circle(CURSOR, (spot.x, spot.y), unit * 0.5 - 1, thick))
            else:
                box = pygame.Rect(_square(spot, unit)).inflate(-2, -2)
                _ring(pen, tuple(box), unit * 0.12, thick)

    def _tiles(self, pen: Pen, scene: Scene) -> None:
        for spot in scene.spots:
            if spot.kind != "tile":
                continue
            box = pygame.Rect(_tile_box(spot, scene))
            picked = spot.id in scene.picked
            pen.draw(rect(PICKED if picked else PANEL_EDGE, tuple(box), radius=box.height / 2),
                     rect(PANEL, tuple(box.inflate(-4, -4)), radius=box.height / 2 - 2))
            size = round(scene.tile[1] * 0.42)
            button = dict(scene.keys).get(spot.id)
            if button is None:
                pen.write(spot.label, (spot.x, spot.y), size, PICKED if picked else TEXT)
                continue
            # The button that picks the tile, drawn as a key, then the tile's name.
            key = pygame.Rect(0, 0, max(pen.width(button, size, True) + round(size * 0.7),
                                        round(size * 1.45)), round(size * 1.44))
            words = pen.width(spot.label, size)
            key.midleft = (spot.x - (key.width + round(size * 0.45) + words) // 2, spot.y)
            pen.draw(rect(INK, tuple(key.inflate(4, 4)), radius=size * 0.3 + 2),
                     rect(CANDIDATE, tuple(key), radius=size * 0.3))
            pen.write(button, key.center, size, INK, bold=True)
            pen.write(spot.label, (key.right + round(size * 0.45), spot.y), size,
                      PICKED if picked else TEXT, anchor="left")

    def _strip(self, pen: Pen, scene: Scene) -> None:
        left, top, width, height = scene.strip
        size = round(height * 0.34)
        # Two rows when the options, or a banner beside the words, need the second one.
        two_rows = bool(scene.options) or bool(scene.prompt and scene.banner)
        first, second = top + height // (4 if two_rows else 2), top + 3 * height // 4
        if scene.prompt:
            pen.write(scene.prompt, (left, first), size, TEXT, anchor="left")
        if scene.banner:
            bold = round(size * 1.08)
            box = pygame.Rect(0, 0, pen.width(scene.banner, bold, True) + 2 * bold,
                              round(bold * 1.7))
            box.center = (left + width // 2, second if two_rows else first)
            pen.draw(rect(PANEL_EDGE, tuple(box), radius=box.height / 2),
                     rect(PANEL, tuple(box.inflate(-4, -4)), radius=box.height / 2 - 2))
            pen.write(scene.banner, box.center, bold, TEXT, bold=True)
        x = left
        for option in scene.options:
            # The key to press, as a key: the one the focus is on is white.
            key = pygame.Rect(x, second - round(size * 0.72), max(
                pen.width(option.button, size, True) + round(size * 0.7), round(size * 1.45)),
                round(size * 1.44))
            pen.draw(rect(INK, tuple(key.inflate(4, 4)), radius=size * 0.3 + 2),
                     rect(CURSOR if option.focused else CANDIDATE, tuple(key), radius=size * 0.3))
            pen.write(option.button, key.center, size, INK, bold=True)
            x = key.right + round(size * 0.4)
            x += pen.write(option.text, (x, second), size, TEXT, anchor="left") + round(size * 1.1)

    # ---- pictures made once ------------------------------------------------------------

    def _sprite(self, name: str, side: int) -> pygame.Surface:
        """The picture ``GAME/NAME`` at ``side`` pixels: read once, scaled once a size."""
        if ("sprite", name, side) not in self._pictures:
            game, _, picture = name.partition("/")
            read = solid(pygame.image.load(str(sprite_file(game, picture))))
            self._pictures["sprite", name, side] = pygame.transform.smoothscale(read, (side, side))
        return self._pictures["sprite", name, side]

    def _ball(self, colour: str, radius: int) -> pygame.Surface:
        """A disc or a stone of ``colour``, lit from the upper left, with the shadow it
        casts: made once a size. ``radius`` is :data:`SMOOTH` times the one it is shown at."""
        if ("ball", colour, radius) not in self._pictures:
            self._pictures["ball", colour, radius] = smooth(_ball(PIECE_COLOURS[colour], radius))
        return self._pictures["ball", colour, radius]


def _ball(fill: tuple[int, int, int], radius: int) -> pygame.Surface:
    """A round piece on a clear ground: its shadow, its rim, and its face in rings that go
    from a shade at the rim to a light near the upper left."""
    margin = max(radius // 5, 2)
    side = 2 * (radius + margin)
    picture = pygame.Surface((side, side), pygame.SRCALPHA)
    middle = side // 2
    pygame.draw.circle(picture, (0, 0, 0, 64), (middle + margin // 3, middle + margin // 2 + 1),
                       radius)
    light_piece = sum(fill) > 384
    shade = tuple(round(part * (0.80 if light_piece else 0.45)) for part in fill)
    light = tuple(min(round(part + (255 - part) * (0.8 if light_piece else 0.32)), 255)
                  for part in fill)
    rim = tuple(round(part * 0.6) for part in shade) if light_piece else (0, 0, 0)
    pygame.draw.circle(picture, rim, (middle, middle), radius)
    rings = max(radius // 3, 16)
    for ring in range(rings):
        part = ring / (rings - 1)
        colour = tuple(round(dark + (bright - dark) * part ** 1.6)
                       for dark, bright in zip(shade, light))
        reach = round((radius - max(radius // 22, 1)) * (1 - 0.82 * part))
        shift = round(radius * 0.34 * part)
        pygame.draw.circle(picture, colour, (middle - shift, middle - shift), max(reach, 1))
    return picture


def _shadow(board: tuple[int, int, int, int], reach: int) -> pygame.Surface:
    """A soft shadow for a board, ``reach`` pixels larger on every side: a dark box scaled
    down and up again, which blurs it."""
    width, height = board[2] + 2 * reach, board[3] + 2 * reach
    sharp = pygame.Surface((width, height), pygame.SRCALPHA)
    pygame.draw.rect(sharp, (0, 0, 0, 110), sharp.get_rect().inflate(-2 * reach, -2 * reach),
                     border_radius=reach // 4)
    small = pygame.transform.smoothscale(sharp, (max(width // 12, 4), max(height // 12, 4)))
    return pygame.transform.smoothscale(small, (width, height))


def _cell(colour: tuple[int, ...], spot: Spot, scene: Scene) -> tuple:
    """A cell filled with ``colour``, in the shape its style of board gives it: the whole
    square, the square inside the grid's lines, or the hexagon inside its outline."""
    unit = scene.unit
    if scene.style == "squares":
        return rect(colour, _square(spot, unit))
    if scene.style == "hex":
        return polygon(colour, _hexagon(spot, unit / math.sqrt(3) - max(unit / 28, 1)))
    gap = max(unit / 40, 1)
    left, top, width, height = _square(spot, unit)
    return rect(colour, (left + gap, top + gap, width - 2 * gap, height - 2 * gap),
                radius=unit * 0.05)


def _hexagon(spot: Spot, reach: float) -> list[tuple[float, float]]:
    """The corners of a hexagon round a cell's centre, ``reach`` pixels from it."""
    return [(spot.x + reach * math.cos(math.radians(30 + 60 * corner)),
             spot.y + reach * math.sin(math.radians(30 + 60 * corner))) for corner in range(6)]


def _ring(pen: Pen, box: tuple[int, int, int, int], radius: float, thick: float) -> None:
    """The cursor round a box: a white outline between two dark hairlines."""
    outer = pygame.Rect(box)
    pen.draw(rect(INK, tuple(outer), radius=radius, width=thick + 2),
             rect(CURSOR, tuple(outer.inflate(-2, -2)), radius=max(radius - 1, 0), width=thick))


def _fill_of(painter: str) -> tuple[int, int, int]:
    """The colour of what a painter draws, as far as it says one."""
    kind, _, rest = painter.partition(":")
    if kind == "letter":
        rest = rest.partition(":")[2] or "black"
    return PIECE_COLOURS.get(rest, (128, 128, 128))


def _cells(scene: Scene) -> list[Spot]:
    return [spot for spot in scene.spots if spot.kind == "cell"]


def _named(scene: Scene, ids: tuple[str, ...]) -> list[Spot]:
    """The spots that ``ids`` name, in the order of ``ids``."""
    spots = {spot.id: spot for spot in scene.spots}
    return [spots[target] for target in ids if target in spots]


def _square(spot: Spot, unit: int) -> tuple[int, int, int, int]:
    """A cell's box: left, top, width, height."""
    return (spot.x - unit // 2, spot.y - unit // 2, unit, unit)


def _cursor_thickness(unit: int) -> int:
    """How thick the cursor's outline is: a twentieth of a cell, from 3 to 6 pixels."""
    return min(max(unit // 20, 3), 6)


def _tile_box(spot: Spot, scene: Scene) -> tuple[int, int, int, int]:
    width, height = scene.tile
    return (spot.x - width // 2, spot.y - height // 2, width, height)


def _label_place(start: Spot, end: Spot, unit: int,
                 taken: dict[tuple[int, int], set[tuple[int, int]]]) -> tuple[int, int]:
    """Where an arrow's label goes: a corner of the cell it points at, on the side it comes
    from, so that the label is by its own arrow's head when two arrows point at one cell, and
    what stands on the cell stays in sight. ``taken`` holds the corners given so far; an
    arrow whose corner is taken gets another."""
    side = -1 if end.x > start.x else 1
    used = taken.setdefault((end.x, end.y), set())
    corner = next((corner for corner in ((side, -1), (side, 1), (-side, -1), (-side, 1))
                   if corner not in used), (side, -1))
    used.add(corner)
    return end.x + corner[0] * round(unit * 0.3), end.y + corner[1] * round(unit * 0.3)


def _arrow(pen: Pen, start: Spot, end: Spot, unit: int) -> None:
    """An arrow from one cell's centre to another's edge: how a movement is pointed at. It
    is drawn twice, the dark one a little larger, so that it has an outline on any ground."""
    length = math.hypot(end.x - start.x, end.y - start.y)
    if length == 0:
        return
    along = ((end.x - start.x) / length, (end.y - start.y) / length)
    across = (-along[1], along[0])

    def outline(grow: float) -> list[tuple[float, float]]:
        shaft, head, half = unit * 0.055 + grow, unit * 0.32 + grow, unit * 0.17 + grow
        short = unit * 0.3 - 1.6 * grow
        tip = (end.x - along[0] * short, end.y - along[1] * short)
        neck = (tip[0] - along[0] * (head + grow), tip[1] - along[1] * (head + grow))
        tail = (start.x - along[0] * grow, start.y - along[1] * grow)
        return [(tail[0] + across[0] * shaft, tail[1] + across[1] * shaft),
                (neck[0] + across[0] * shaft, neck[1] + across[1] * shaft),
                (neck[0] + across[0] * half, neck[1] + across[1] * half), tip,
                (neck[0] - across[0] * half, neck[1] - across[1] * half),
                (neck[0] - across[0] * shaft, neck[1] - across[1] * shaft),
                (tail[0] - across[0] * shaft, tail[1] - across[1] * shaft)]

    pen.draw(polygon(INK, outline(max(unit * 0.02, 1.5))), polygon(CANDIDATE, outline(0.0)))
