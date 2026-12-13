"""How a scene is drawn: off screen, with pygame's surfaces, into an array of RGB bytes.

Nothing here opens a window, and nothing reads a clock: a frame follows from its scene alone.
The cursor, the picks, the targets and the candidates are told apart by their shapes and their
lightness first, so that they read the same without colour vision.
"""

from __future__ import annotations

import math
from importlib import resources

import numpy as np
import pygame

from ..game import sprite_file
from .layout import Spot
from .scene import Scene

BACKGROUND = (64, 64, 64)
TEXT = (240, 240, 240)
DIM_TEXT = (176, 176, 176)
#: Cool squares, on which pieces of warm colours stand out, the light ones and the dark.
LIGHT_SQUARE, DARK_SQUARE = (222, 227, 230), (140, 162, 173)
GRID_FILL, GRID_LINE = (226, 214, 190), (92, 80, 66)
LINES_FILL, LINES_LINE = (220, 180, 96), (40, 30, 20)
TILE_FILL, TILE_EDGE = (96, 96, 96), (150, 150, 150)
#: The colours of marks, from Okabe and Ito's palette for every kind of colour vision.
LAST_MOVE = (86, 180, 233)
TARGET = (0, 158, 115)
PICKED = (240, 228, 66)
CANDIDATE = (230, 159, 0)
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
    """Draws scenes. It keeps the fonts it has opened and the last board it drew, since a
    board stays the same from frame to frame."""

    def __init__(self) -> None:
        pygame.font.init()
        self._fonts: dict[tuple[bool, int], pygame.font.Font] = {}
        self._sprites: dict[tuple[str, int], pygame.Surface] = {}
        self._board_of: tuple | None = None
        self._board: pygame.Surface | None = None

    def frame(self, scene: Scene) -> np.ndarray:
        """``scene`` as ``(height, width, 3)`` RGB bytes, read-only."""
        surface = pygame.Surface(scene.size)
        surface.fill(BACKGROUND)
        if scene.overlay == "fixation":
            self._cross(surface, scene)
        else:
            surface.blit(self._board_layer(scene), (0, 0))
            self._marks_under(surface, scene)
            self._pieces(surface, scene)
            self._tiles(surface, scene)
            self._marks_over(surface, scene)
            self._strip(surface, scene)
        frame = np.ascontiguousarray(pygame.surfarray.array3d(surface).swapaxes(0, 1))
        frame.flags.writeable = False
        return frame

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
            getattr(self, f"_board_of_{scene.style}")(layer, scene)
            self._board_of, self._board = key, layer
        return self._board

    def _board_of_squares(self, layer: pygame.Surface, scene: Scene) -> None:
        for spot in _cells(scene):
            dark = (round(spot.column) + round(spot.row)) % 2
            pygame.draw.rect(layer, DARK_SQUARE if dark else LIGHT_SQUARE,
                             _square(spot, scene.unit))

    def _board_of_grid(self, layer: pygame.Surface, scene: Scene) -> None:
        width = max(scene.unit // 32, 1)
        for spot in _cells(scene):
            pygame.draw.rect(layer, GRID_FILL, _square(spot, scene.unit))
            pygame.draw.rect(layer, GRID_LINE, _square(spot, scene.unit), width)

    def _board_of_lines(self, layer: pygame.Surface, scene: Scene) -> None:
        pygame.draw.rect(layer, LINES_FILL, scene.board)
        width = max(scene.unit // 24, 1)
        cells = _cells(scene)
        by_id = {spot.id: spot for spot in cells}
        joined = [(by_id[one], by_id[other]) for one, other in scene.edges]
        if not joined:
            for along in ("row", "column"):
                for line in sorted({getattr(spot, along) for spot in cells}):
                    on_it = sorted((spot for spot in cells if getattr(spot, along) == line),
                                   key=lambda spot: (spot.x, spot.y))
                    joined.append((on_it[0], on_it[-1]))
        for one, other in joined:
            pygame.draw.line(layer, LINES_LINE, (one.x, one.y), (other.x, other.y), width)
        for spot in cells:
            if spot.mark == "star":
                pygame.draw.circle(layer, LINES_LINE, (spot.x, spot.y), max(scene.unit // 10, 3))

    def _board_of_hex(self, layer: pygame.Surface, scene: Scene) -> None:
        radius = scene.unit / math.sqrt(3)
        for spot in _cells(scene):
            corners = [(spot.x + radius * math.cos(math.radians(30 + 60 * corner)),
                        spot.y + radius * math.sin(math.radians(30 + 60 * corner)))
                       for corner in range(6)]
            pygame.draw.polygon(layer, GRID_FILL, corners)
            pygame.draw.polygon(layer, GRID_LINE, corners, max(scene.unit // 32, 1))

    def _marks_under(self, surface: pygame.Surface, scene: Scene) -> None:
        """The last move's cells, tinted under the pieces."""
        if not scene.last_move:
            return
        tint = pygame.Surface((scene.unit, scene.unit), pygame.SRCALPHA)
        tint.fill((*LAST_MOVE, 110))
        for spot in _named(scene, scene.last_move):
            if spot.kind == "cell":
                surface.blit(tint, _square(spot, scene.unit)[:2])

    def _pieces(self, surface: pygame.Surface, scene: Scene) -> None:
        spots = {spot.id: spot for spot in scene.spots}
        for target, painter, count in scene.pieces:
            spot = spots[target]
            kind, _, rest = painter.partition(":")
            if kind == "sprite":
                picture = self._sprite(rest, round(scene.unit * PAINTERS[kind]))
                surface.blit(picture, picture.get_rect(center=(spot.x, spot.y)))
            elif kind == "letter":
                letter, _, colour = rest.partition(":")
                self._write(surface, letter, (spot.x, spot.y), round(scene.unit * 0.6),
                            PIECE_COLOURS[colour or "black"], bold=True)
            else:
                fill = PIECE_COLOURS[rest]
                edge = (24, 24, 24) if sum(fill) > 384 else (208, 208, 208)
                radius = round(scene.unit * PAINTERS[kind])
                pygame.draw.circle(surface, fill, (spot.x, spot.y), radius)
                pygame.draw.circle(surface, edge, (spot.x, spot.y), radius,
                                   max(scene.unit // 40, 1))
            if count > 1:
                self._write(surface, str(count),
                            (spot.x + scene.unit // 4, spot.y + scene.unit // 4),
                            round(scene.unit * 0.3), CANDIDATE, bold=True)

    def _marks_over(self, surface: pygame.Surface, scene: Scene) -> None:
        """Over the pieces: the targets, the picks, the candidates, then the cursor."""
        unit = scene.unit
        for spot in _named(scene, scene.targets):
            if spot.kind == "cell":
                pygame.draw.circle(surface, (24, 24, 24), (spot.x, spot.y), unit // 6 + 2,
                                   max(unit // 20, 3) + 4)
                pygame.draw.circle(surface, TARGET, (spot.x, spot.y), unit // 6,
                                   max(unit // 20, 3))
        thick = _cursor_thickness(unit)
        for spot in _named(scene, scene.picked):
            if spot.kind == "cell":
                # Inside the cursor's outline, which is often on the same cell.
                inside = pygame.Rect(_square(spot, unit)).inflate(-2 * thick - 4, -2 * thick - 4)
                _corners(surface, tuple(inside), PICKED, thick)
        corners: dict[tuple[int, int], set[tuple[int, int]]] = {}
        for kind, cells, label in scene.marks:
            ends = _named(scene, cells)
            if not ends:
                continue
            where, radius = (ends[-1].x, ends[-1].y), 0.3
            if kind == "arrow" and len(ends) == 2:
                _arrow(surface, ends[0], ends[1], unit)
                where = _label_place(ends[0], ends[1], unit, corners)
                radius = 0.2
            pygame.draw.circle(surface, CANDIDATE, where, round(unit * radius))
            pygame.draw.circle(surface, (24, 24, 24), where, round(unit * radius),
                               max(unit // 32, 2))
            if label:
                self._write(surface, label, where, round(unit * radius * 1.35), (24, 24, 24),
                            bold=True)
        if scene.cursor is not None:
            spot = _named(scene, (scene.cursor,))[0]
            box = _square(spot, unit) if spot.kind == "cell" else _tile_box(spot, scene)
            pygame.draw.rect(surface, (0, 0, 0), box, thick)
            pygame.draw.rect(surface, (255, 255, 255),
                             pygame.Rect(box).inflate(-2 * (thick // 2), -2 * (thick // 2)),
                             thick // 2)

    def _tiles(self, surface: pygame.Surface, scene: Scene) -> None:
        for spot in scene.spots:
            if spot.kind != "tile":
                continue
            box = _tile_box(spot, scene)
            pygame.draw.rect(surface, TILE_FILL, box, border_radius=8)
            edge = (PICKED if spot.id in scene.picked
                    else TARGET if spot.id in scene.targets else TILE_EDGE)
            pygame.draw.rect(surface, edge, box, 3, border_radius=8)
            self._write(surface, spot.label, (spot.x, spot.y), round(scene.tile[1] * 0.42), TEXT)

    def _strip(self, surface: pygame.Surface, scene: Scene) -> None:
        left, top, width, height = scene.strip
        size = round(height * 0.36)
        # Two rows when the options, or a banner beside the words, need the second one.
        two_rows = bool(scene.options) or bool(scene.prompt and scene.banner)
        first, second = top + height // (4 if two_rows else 2), top + 3 * height // 4
        if scene.prompt:
            self._write(surface, scene.prompt, (left, first), size, DIM_TEXT, anchor="left")
        if scene.banner:
            self._write(surface, scene.banner, (left + width // 2, second if two_rows else first),
                        round(size * 1.15), TEXT, bold=True)
        x = left
        for option in scene.options:
            y = second
            label = self._font(True, size).render(f" {option.button} ", True, (24, 24, 24),
                                                  PICKED if option.focused else CANDIDATE)
            surface.blit(label, label.get_rect(midleft=(x, y)))
            x += label.get_width() + 8
            x += self._write(surface, option.text, (x, y), size, TEXT, anchor="left") + 28

    def _sprite(self, name: str, side: int) -> pygame.Surface:
        """The picture ``GAME/NAME`` at ``side`` pixels: read once, scaled once a size."""
        if (name, side) not in self._sprites:
            game, _, picture = name.partition("/")
            read = pygame.image.load(str(sprite_file(game, picture)))
            self._sprites[name, side] = pygame.transform.smoothscale(read, (side, side))
        return self._sprites[name, side]

    # ---- words -------------------------------------------------------------------------

    def _font(self, bold: bool, size: int) -> pygame.font.Font:
        if (bold, size) not in self._fonts:
            name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
            with resources.as_file(resources.files("boardgames_gym") / "fonts" / name) as path:
                self._fonts[bold, size] = pygame.font.Font(str(path), size)
        return self._fonts[bold, size]

    def _write(self, surface: pygame.Surface, words: str, where: tuple[int, int], size: int,
               colour: tuple[int, int, int], bold: bool = False, anchor: str = "centre") -> int:
        """Write ``words`` centred on ``where``, or starting there (``anchor="left"``);
        return their width."""
        written = self._font(bold, size).render(words, True, colour)
        box = (written.get_rect(midleft=where) if anchor == "left"
               else written.get_rect(center=where))
        surface.blit(written, box)
        return written.get_width()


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
    """How thick the cursor's outline is: a sixteenth of a cell, from 4 to 8 pixels."""
    return min(max(unit // 16, 4), 8)


def _tile_box(spot: Spot, scene: Scene) -> tuple[int, int, int, int]:
    width, height = scene.tile
    return (spot.x - width // 2, spot.y - height // 2, width, height)


def _corners(surface: pygame.Surface, box: tuple[int, int, int, int],
             colour: tuple[int, int, int], thick: int) -> None:
    """A bracket at each corner of ``box``: how a pick is marked."""
    left, top, width, height = box
    arm = max(width // 4, 2 * thick)
    for x, towards_x in ((left, 1), (left + width, -1)):
        for y, towards_y in ((top, 1), (top + height, -1)):
            across = pygame.Rect(min(x, x + towards_x * arm), min(y, y + towards_y * thick),
                                 arm, thick)
            down = pygame.Rect(min(x, x + towards_x * thick), min(y, y + towards_y * arm),
                               thick, arm)
            for bar in (across, down):
                pygame.draw.rect(surface, (24, 24, 24), bar.inflate(2, 2))
                pygame.draw.rect(surface, colour, bar)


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


def _arrow(surface: pygame.Surface, start: Spot, end: Spot, unit: int) -> None:
    """An arrow from one cell's centre to another's edge: how a movement is pointed at."""
    length = math.hypot(end.x - start.x, end.y - start.y)
    if length == 0:
        return
    along = ((end.x - start.x) / length, (end.y - start.y) / length)
    across = (-along[1], along[0])
    head, half = unit * 0.34, unit * 0.2
    tip = (end.x - along[0] * unit * 0.3, end.y - along[1] * unit * 0.3)
    neck = (tip[0] - along[0] * head, tip[1] - along[1] * head)
    pygame.draw.line(surface, CANDIDATE, (start.x, start.y), neck, max(unit // 8, 4))
    pygame.draw.polygon(surface, CANDIDATE, [
        tip, (neck[0] + across[0] * half, neck[1] + across[1] * half),
        (neck[0] - across[0] * half, neck[1] - across[1] * half)])
