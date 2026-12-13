"""A pen that draws smooth shapes, pictures and words on a surface.

pygame's own shapes have jagged edges. A shape here is drawn :data:`SMOOTH` times larger than
it is shown, on a patch of its own, and scaled down, which smooths its edges. The patch is
kept, since most shapes come again: a dot, a ring, the cursor. Patches and pictures hold
their colours multiplied by how solid they are, which is what scaling needs to leave no dark
fringe round a light shape.
"""

from __future__ import annotations

import math

import pygame

from .fonts import Fonts

#: Shapes are drawn this many times larger than they are shown, then scaled down.
SMOOTH = 2
#: The patches kept take this many bytes at most; the least lately used go first.
KEPT_BYTES = 16 * 2 ** 20

#: A shape: its kind, its colour (a fourth part says how solid, up to 255), then where it
#: is, in pixels :data:`SMOOTH` times smaller than a frame's.
Shape = tuple


def rect(colour: tuple[int, ...], box: tuple[float, float, float, float], radius: float = 0.0,
         width: float = 0.0) -> Shape:
    """A box (left, top, width, height), filled, or outlined ``width`` thick; its corners
    rounded by ``radius``."""
    return ("rect", tuple(colour), *(round(part * SMOOTH) for part in box),
            round(radius * SMOOTH), round(width * SMOOTH))


def circle(colour: tuple[int, ...], centre: tuple[float, float], radius: float,
           width: float = 0.0) -> Shape:
    """A disc, or a ring ``width`` thick."""
    return ("circle", tuple(colour), round(centre[0] * SMOOTH), round(centre[1] * SMOOTH),
            round(radius * SMOOTH), round(width * SMOOTH))


def polygon(colour: tuple[int, ...], points: list[tuple[float, float]]) -> Shape:
    """A filled shape with corners at ``points``."""
    return ("polygon", tuple(colour),
            tuple((round(x * SMOOTH), round(y * SMOOTH)) for x, y in points))


def line(colour: tuple[int, ...], start: tuple[float, float], end: tuple[float, float],
         width: float) -> Shape:
    """A straight stroke ``width`` thick, with square ends."""
    length = math.hypot(end[0] - start[0], end[1] - start[1]) or 1.0
    across = ((start[1] - end[1]) / length * width / 2, (end[0] - start[0]) / length * width / 2)
    return polygon(colour, [(start[0] + across[0], start[1] + across[1]),
                            (end[0] + across[0], end[1] + across[1]),
                            (end[0] - across[0], end[1] - across[1]),
                            (start[0] - across[0], start[1] - across[1])])


def _bounds(shape: Shape) -> tuple[int, int, int, int]:
    """The left, top, right and bottom of what a shape covers."""
    if shape[0] == "rect":
        left, top, wide, high = shape[2:6]
        return left, top, left + wide, top + high
    if shape[0] == "circle":
        x, y, reach = shape[2:5]
        return x - reach - 1, y - reach - 1, x + reach + 1, y + reach + 1
    return (min(x for x, _ in shape[2]), min(y for _, y in shape[2]),
            max(x for x, _ in shape[2]) + 1, max(y for _, y in shape[2]) + 1)


def _moved(shape: Shape, by: tuple[int, int]) -> Shape:
    """The shape, ``by`` further right and down."""
    if shape[0] == "polygon":
        return (*shape[:2], tuple((x + by[0], y + by[1]) for x, y in shape[2]))
    return (*shape[:2], shape[2] + by[0], shape[3] + by[1], *shape[4:])


def _put(surface: pygame.Surface, shape: Shape) -> None:
    """Draw a shape at its own size, with pygame's jagged edges."""
    if shape[0] == "rect":
        pygame.draw.rect(surface, shape[1], shape[2:6], shape[7], border_radius=shape[6])
    elif shape[0] == "circle":
        pygame.draw.circle(surface, shape[1], shape[2:4], shape[4], shape[5])
    else:
        pygame.draw.polygon(surface, shape[1], shape[2])


def _is_plain(shape: Shape) -> bool:
    """Whether a shape is a solid box with square corners on whole pixels of the frame:
    nothing of it needs smoothing."""
    return (shape[0] == "rect" and not shape[6] and not shape[7]
            and (len(shape[1]) == 3 or shape[1][3] == 255)
            and not any(part % SMOOTH for part in shape[2:6]))


def smooth(large: pygame.Surface) -> pygame.Surface:
    """A picture drawn :data:`SMOOTH` times too large, at its size: scaled down with its
    colours multiplied by how solid they are, as :meth:`Pen.picture` lays them."""
    size = (large.get_width() // SMOOTH, large.get_height() // SMOOTH)
    return pygame.transform.smoothscale(large.premul_alpha(), size)


def solid(picture: pygame.Surface) -> pygame.Surface:
    """Any picture, with its colours multiplied by how solid they are. One with no
    see-through part of its own is taken as solid all over."""
    if not picture.get_flags() & pygame.SRCALPHA:
        whole = pygame.Surface(picture.get_size(), pygame.SRCALPHA)
        whole.blit(picture, (0, 0))
        picture = whole
    return picture.premul_alpha()


class Patches:
    """The patches a pen has made, kept for the next time the same shapes are drawn."""

    def __init__(self) -> None:
        self._kept: dict[tuple, pygame.Surface] = {}
        self._bytes = 0

    def __len__(self) -> int:
        return len(self._kept)

    def get(self, key: tuple) -> pygame.Surface | None:
        """The patch kept under ``key``, which is now the latest used; None if there is
        none."""
        patch = self._kept.pop(key, None)
        if patch is not None:
            self._kept[key] = patch
        return patch

    def keep(self, key: tuple, patch: pygame.Surface) -> None:
        """Keep a patch, and drop the least lately used while they take too much."""
        self._kept[key] = patch
        self._bytes += _bytes(patch)
        while self._bytes > KEPT_BYTES and len(self._kept) > 1:
            self._bytes -= _bytes(self._kept.pop(next(iter(self._kept))))


def _bytes(patch: pygame.Surface) -> int:
    return patch.get_width() * patch.get_height() * 4


class Pen:
    """Draws on ``surface``, in its own pixels.

    :param patches: the patches to draw with and to add to: one set for all the pens of a
        painter.
    :param fonts: what writes the words.
    """

    def __init__(self, surface: pygame.Surface, patches: Patches, fonts: Fonts) -> None:
        self.surface, self._patches, self._fonts = surface, patches, fonts

    def draw(self, *shapes: Shape) -> None:
        """Draw shapes with smooth edges, the later over the earlier. A colour with a fourth
        part lets what is under it show through."""
        boxes = [_bounds(shape) for shape in shapes]
        left, top = min(box[0] for box in boxes), min(box[1] for box in boxes)
        right, bottom = max(box[2] for box in boxes), max(box[3] for box in boxes)
        if len(shapes) == 1 and _is_plain(shapes[0]):
            self.surface.fill(shapes[0][1][:3], (left // SMOOTH, top // SMOOTH,
                                                 (right - left) // SMOOTH,
                                                 (bottom - top) // SMOOTH))
            return
        # The patch starts on a pixel of the surface, one pixel clear of the shapes.
        x, y = left // SMOOTH - 1, top // SMOOTH - 1
        size = (-(-right // SMOOTH) + 1 - x, -(-bottom // SMOOTH) + 1 - y)
        key = (size, tuple(_moved(shape, (-x * SMOOTH, -y * SMOOTH)) for shape in shapes))
        patch = self._patches.get(key)
        if patch is None:
            large = pygame.Surface((size[0] * SMOOTH, size[1] * SMOOTH), pygame.SRCALPHA)
            for shape in key[1]:
                _put(large, shape)
            patch = smooth(large)
            self._patches.keep(key, patch)
        self.surface.blit(patch, (x, y), special_flags=pygame.BLEND_PREMULTIPLIED)

    def picture(self, picture: pygame.Surface, centre: tuple[float, float]) -> None:
        """Lay a picture from :func:`smooth` or :func:`solid`, centred."""
        self.surface.blit(picture, picture.get_rect(center=(round(centre[0]), round(centre[1]))),
                          special_flags=pygame.BLEND_PREMULTIPLIED)

    def write(self, words: str, where: tuple[float, float], size: int,
              colour: tuple[int, int, int], bold: bool = False, anchor: str = "centre") -> int:
        """Write ``words`` centred on ``where``, or starting there (``anchor="left"``), or
        ending there (``"right"``); return their width."""
        return self._fonts.write(self.surface, words, where, size, colour, bold, anchor)

    def width(self, words: str, size: int, bold: bool = False) -> int:
        """How wide ``words`` are, in pixels."""
        return self._fonts.width(words, size, bold)
