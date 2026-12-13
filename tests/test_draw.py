"""The painter draws every part of a scene, and a frame is its scene's picture and no other."""

import dataclasses

import numpy as np
import pytest

from boardgames_gym.game import make_game
from boardgames_gym.render.draw import BACKGROUND, TEXT, Painter, check_painter
from boardgames_gym.render.layout import make_layout
from boardgames_gym.render.scene import Option, Scene


def scene_of(game_name: str, **rules) -> Scene:
    game = make_game(game_name, **rules)
    layout = make_layout(game, game.board())
    return Scene(layout.size, game.board().style, layout.unit, layout.board, layout.centre,
                 layout.strip, layout.tile, layout.spots, game.board().edges)


def test_the_fixation_is_a_cross_on_the_background_and_nothing_else():
    scene = dataclasses.replace(scene_of("kinarow"), overlay="fixation")
    frame = Painter().frame(scene)
    x, y = scene.centre
    assert tuple(frame[y, x]) == TEXT and tuple(frame[y, x + 12]) == TEXT
    assert tuple(frame[y + 12, x]) == TEXT
    colours = {tuple(colour) for colour in frame.reshape(-1, 3)}
    assert colours == {BACKGROUND, TEXT}


@pytest.mark.parametrize("game, rules", [
    ("kinarow", {}), ("toypicks", {"style": "lines"}), ("toypicks", {}), ("toydice", {})])
def test_every_part_of_a_scene_is_drawn_on_every_style_of_board(game, rules):
    bare = scene_of(game, **rules)
    cells = [spot.id for spot in bare.spots if spot.kind == "cell"]
    tiles = [spot.id for spot in bare.spots if spot.kind == "tile"]
    painter = Painter()
    seen = [painter.frame(bare)]
    for change in (
            {"pieces": ((cells[0], "disc:black", 1), (cells[1], "stone:white", 3),
                        (cells[2], "letter:K", 1), (cells[3], "letter:Q:white", 1))},
            {"cursor": cells[0]}, {"cursor": tiles[0]} if tiles else {"cursor": cells[1]},
            {"picked": (cells[1],)}, {"targets": tuple(cells[:3] + tiles)},
            {"last_move": (cells[0], cells[2])},
            {"marks": (("arrow", (cells[0], cells[3]), "1"), ("cell", (cells[1],), "2"))},
            {"options": (Option("A", "one seed", True), Option("B", "two seeds"))},
            {"prompt": "black to move"}, {"banner": "pass?"}):
        frame = painter.frame(dataclasses.replace(bare, **change))
        assert frame.shape == (768, 1024, 3) and frame.dtype == np.uint8
        assert not any(np.array_equal(frame, other) for other in seen), (
            f"{list(change)} changes nothing in the picture")
        seen.append(frame)


def test_the_same_scene_is_the_same_picture_from_two_painters():
    scene = dataclasses.replace(scene_of("kinarow", rows=6, cols=7, k=4), cursor="d3",
                                pieces=(("d1", "disc:black", 1),), prompt="white to move")
    assert np.array_equal(Painter().frame(scene), Painter().frame(scene))


@pytest.mark.parametrize("painter", ["disc:black", "stone:white", "letter:K", "letter:Q:red",
                                     "sprite:wK"])
def test_painters_that_exist_are_taken(painter):
    check_painter(painter)


@pytest.mark.parametrize("painter", ["picture:x", "disc", "disc:pink", "letter", "letter:",
                                     "letter:K:pink", "sprite:", "sprite:folder/x", ""])
def test_a_painter_that_cannot_be_drawn_is_refused(painter):
    with pytest.raises(ValueError, match="painter"):
        check_painter(painter)


def test_a_sprite_is_refused_when_its_game_has_no_such_picture_and_drawn_when_it_has():
    check_painter("sprite:wK", "chess")
    with pytest.raises(ValueError, match="no picture"):
        check_painter("sprite:wX", "chess")
    with pytest.raises(ValueError, match="no game"):
        check_painter("sprite:wK", "checkersss")
    bare = scene_of("chess")
    with_king = dataclasses.replace(bare, pieces=(("e1", "sprite:chess/wK", 1),))
    painter = Painter()
    assert not np.array_equal(painter.frame(with_king), painter.frame(bare))


def test_arrows_to_one_cell_have_their_labels_in_corners_of_their_own():
    from boardgames_gym.render.draw import _label_place
    from boardgames_gym.render.layout import Spot

    def spot(x: int, y: int) -> Spot:
        return Spot(f"{x},{y}", "cell", x, y)

    taken: dict = {}
    target = spot(300, 300)
    from_left = _label_place(spot(100, 300), target, 100, taken)
    from_right = _label_place(spot(500, 300), target, 100, taken)
    assert from_left == (270, 270) and from_right == (330, 270)    # each over its own head
    again_from_left = _label_place(spot(200, 300), target, 100, taken)
    assert again_from_left == (270, 330)                           # the corner was taken
    from_below = _label_place(spot(300, 500), target, 100, taken)
    assert from_below == (330, 330)
    assert _label_place(spot(100, 300), spot(300, 100), 100, taken) == (270, 70)   # elsewhere
