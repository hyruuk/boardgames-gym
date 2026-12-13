"""The pen: smooth shapes, the same wherever and whenever they are drawn, and the fonts."""

import numpy as np
import pygame

from boardgames_gym.render import shapes
from boardgames_gym.render.fonts import Fonts
from boardgames_gym.render.shapes import Patches, Pen, circle, line, polygon, rect, smooth, solid

WHITE, BLACK, ORANGE = (255, 255, 255), (0, 0, 0), (200, 100, 50)


def drawn(ground: tuple, *what: tuple, size: tuple = (60, 60), patches: Patches | None = None):
    """The pixels ``[x, y]`` of a surface of ``ground`` with shapes drawn on it."""
    surface = pygame.Surface(size)
    surface.fill(ground)
    Pen(surface, patches if patches is not None else Patches(), Fonts()).draw(*what)
    return pygame.surfarray.array3d(surface)


def test_a_shape_has_its_colour_inside_and_shades_of_it_at_its_edge():
    picture = drawn(BLACK, circle(ORANGE, (30, 30), 20.5))
    assert tuple(picture[30, 30]) == ORANGE and tuple(picture[5, 5]) == BLACK
    across = {tuple(colour) for colour in picture[:, 30]}
    assert len(across) > 2 and all(red >= green >= blue for red, green, blue in across)


def test_a_light_shape_on_a_light_ground_has_no_dark_fringe():
    picture = drawn(WHITE, circle(WHITE, (30, 30), 20.5), rect(WHITE, (5.5, 5.5, 20, 10), 4),
                    polygon(WHITE, [(40.5, 40.5), (55, 42), (47, 56.5)]))
    assert picture.min() == 255


def test_a_see_through_colour_lets_the_ground_show():
    picture = drawn((200, 0, 0), rect((0, 0, 0, 128), (10, 10, 20, 20)))
    assert abs(int(picture[20, 20, 0]) - 100) <= 1 and tuple(picture[5, 5]) == (200, 0, 0)


def test_a_later_shape_covers_an_earlier_one():
    picture = drawn(BLACK, circle(WHITE, (30, 30), 20), circle(ORANGE, (30, 30), 12))
    assert tuple(picture[30, 30]) == ORANGE and tuple(picture[30, 13]) == WHITE


def test_a_solid_box_on_whole_pixels_is_filled_as_it_is():
    picture = drawn(BLACK, rect(ORANGE, (10, 12, 20, 16)))
    assert (picture[10:30, 12:28] == ORANGE).all()
    assert int(picture.sum()) == 20 * 16 * sum(ORANGE)


def test_a_line_is_as_thick_as_asked_and_a_ring_is_hollow():
    picture = drawn(BLACK, line(WHITE, (10, 30), (50, 30), 4))
    assert (picture[12:48, 28:32] == 255).all() and (picture[12:48, 26] == 0).all()
    ring = drawn(BLACK, circle(WHITE, (30, 30), 20, 4))
    assert tuple(ring[30, 30]) == BLACK and tuple(ring[30, 12]) == WHITE


def test_a_shape_is_the_same_wherever_it_is_and_from_a_kept_patch():
    patches = Patches()
    one = drawn((40, 80, 120), circle(ORANGE, (20, 20), 9, 3), patches=patches)
    other = drawn((40, 80, 120), circle(ORANGE, (37, 31), 9, 3), patches=patches)
    assert np.array_equal(one[8:33, 8:33], other[25:50, 19:44])
    assert len(patches) == 1                                # the second came from the first
    assert np.array_equal(other, drawn((40, 80, 120), circle(ORANGE, (37, 31), 9, 3)))


def test_the_patches_kept_are_bounded_and_one_dropped_is_made_again(monkeypatch):
    monkeypatch.setattr(shapes, "KEPT_BYTES", 40_000)
    patches = Patches()
    first = drawn(BLACK, circle(WHITE, (50, 50), 10), size=(100, 100), patches=patches)
    for radius in range(11, 40):
        drawn(BLACK, circle(WHITE, (50, 50), radius), size=(100, 100), patches=patches)
    assert 1 <= len(patches) < 10
    again = drawn(BLACK, circle(WHITE, (50, 50), 10), size=(100, 100), patches=patches)
    assert np.array_equal(again, first)


def test_any_picture_is_made_ready_for_the_pen():
    plain = pygame.Surface((4, 4))                          # with no see-through part
    plain.fill(ORANGE)
    assert tuple(solid(plain).get_at((0, 0))) == (*ORANGE, 255)
    clear = pygame.Surface((4, 4), pygame.SRCALPHA)
    clear.fill((*ORANGE, 128))
    half = solid(clear).get_at((0, 0))
    assert half[3] == 128 and all(abs(part - whole / 2) <= 1 for part, whole in zip(half, ORANGE))
    small = smooth(clear)
    assert small.get_size() == (2, 2) and small.get_at((0, 0))[3] == 128
    surface = pygame.Surface((8, 8))
    surface.fill(WHITE)
    Pen(surface, Patches(), Fonts()).picture(solid(clear), (4, 4))
    middle = surface.get_at((4, 4))                         # half orange, half the white
    assert all(abs(part - (whole + 255) / 2) <= 2 for part, whole in zip(middle, ORANGE))
    assert tuple(surface.get_at((0, 0)))[:3] == WHITE


def test_words_are_written_in_the_first_font_that_has_their_letters():
    fonts = Fonts()
    assert fonts.font("black to move", 20) is fonts.font("Can white capture a stone?", 20)
    assert fonts.font("♚", 20) is not fonts.font("K", 20)      # a chess king: DejaVu's
    assert fonts.font("pass", 20, bold=True) is not fonts.font("pass", 20)
    assert fonts.width("pass", 20, bold=True) > fonts.width("pass", 20) > 0
    surface = pygame.Surface((200, 40))
    pen = Pen(surface, Patches(), fonts)
    assert pen.write("pass", (100, 20), 20, WHITE) == pen.width("pass", 20)
    lit = pygame.surfarray.array3d(surface).max(axis=2) > 0
    columns = np.flatnonzero(lit.any(axis=1))
    assert abs((columns[0] + columns[-1]) / 2 - 100) <= 2           # centred where asked
    surface.fill(BLACK)
    pen.write("pass", (100, 20), 20, WHITE, anchor="left")
    lit = pygame.surfarray.array3d(surface).max(axis=2) > 0
    assert 100 <= np.flatnonzero(lit.any(axis=1))[0] <= 103
