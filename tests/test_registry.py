"""Games and envs are found by their names, and a wrong one is refused with what is wrong."""

import gymnasium
import pytest

import boardgames_gym  # noqa: F401  (registers the envs)
from boardgames_gym.game import (Board, Cell, Choice, Game, Tile, Zone, envs, games, grid_shape,
                                 make_game, register_env, register_game)


def test_the_shipped_games_and_the_toys_are_registered():
    assert {"chess", "go", "toydice", "toypicks", "toydrop"} <= set(games())
    assert envs()["CaptureGo-v0"] == ("go", {"size": 7, "capture_win": 1})
    # The package ships chess and Go, and nothing else.
    shipped = {game for game, _ in envs().values()} - {
        "toydice", "toypicks", "toydrop"} - {game for game in games() if game.startswith("broken")}
    assert shipped == {"chess", "go"}


def test_an_env_id_makes_its_game_with_its_rules_through_gymnasium():
    env = gymnasium.make("CaptureGo5x5-v0")
    assert env.unwrapped.game.describe() == {"size": 5, "komi": 7.5, "capture_win": 1,
                                             "move_limit": 75, "remove_dead": True}
    # An argument given to make comes over the env id's own.
    env = gymnasium.make("CaptureGo5x5-v0", size=6, capture_win=3)
    assert env.unwrapped.game.describe()["size"] == 6
    assert env.unwrapped.game.describe()["capture_win"] == 3


def test_an_unknown_game_or_rule_is_refused():
    with pytest.raises(ValueError, match="no game 'chekers'"):
        make_game("chekers")
    with pytest.raises(ValueError, match="go.*unexpected keyword"):
        make_game("go", rows=3)


def test_a_game_without_a_name_or_pieces_is_not_registered():
    class Nameless(Game):
        piece_codes = {"x": "disc:black"}

    class Bare(Game):
        name = "bare"

    class TwoNamesThreePlayers(Game):
        name = "crowded"
        players = 3
        piece_codes = {"x": "disc:black"}

    for game, message in ((Nameless, "not a plain word"), (Bare, "no piece_codes"),
                          (TwoNamesThreePlayers, "3 players, 2 player_names")):
        with pytest.raises(ValueError, match=message):
            register_game(game)


def test_two_games_cannot_share_a_name_nor_two_envs_an_id():
    class Usurper(Game):
        name = "go"
        piece_codes = {"x": "disc:black"}

    with pytest.raises(ValueError, match="already"):
        register_game(Usurper)
    with pytest.raises(ValueError, match="already"):
        register_env("CaptureGo-v0", "go", size=5, capture_win=3)
    with pytest.raises(ValueError, match="no game"):
        register_env("Nothing-v0", "nothing")
    register_env("CaptureGo-v0", "go", size=7, capture_win=1)       # the same again: fine


def test_a_board_checks_its_ids_zones_edges_and_style():
    cells = (Cell("a", 0, 0), Cell("b", 1, 0))
    assert Board(cells).targets == ("a", "b")
    for arguments, message in (
            ({"cells": ()}, "no cell"),
            ({"cells": cells, "style": "round"}, "style"),
            ({"cells": cells, "tiles": (Tile("a", "a"),)}, "given twice"),
            ({"cells": cells, "choices": (Choice("x", "x"), Choice("x", "y"))}, "given twice"),
            ({"cells": cells, "zones": (Zone("z", ("a", "c")),)}, "names no cell"),
            ({"cells": cells, "zones": (Zone("z", ()),)}, "names no cell"),
            ({"cells": cells, "edges": (("a", "c"),)}, "does not join")):
        with pytest.raises(ValueError, match=message):
            Board(**arguments)


def test_a_full_grid_is_observed_as_rows_and_columns_anything_else_as_a_list():
    grid = Board(tuple(Cell(f"{x}{y}", x, y) for y in range(2) for x in range(3)))
    assert grid_shape(grid) == (2, 3)
    holed = Board(tuple(Cell(f"{x}{y}", x, y) for y in range(2) for x in range(3))[:-1])
    assert grid_shape(holed) == (5,)
    assert make_game("toydrop", cols=9, rows=4).observation_space().shape == (2, 4, 9)
