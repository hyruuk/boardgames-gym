"""The rules of k in a row."""

import pytest

from boardgames_gym.game import make_game


def play(game, *moves: str):
    state = game.initial()
    for move in moves:
        state = game.apply(state, move)
    return state


def test_a_line_of_k_wins_in_each_direction():
    game = make_game("kinarow", rows=3, cols=3, k=3)
    for moves in (("a1", "a2", "b1", "b2", "c1"),        # a row
                  ("a1", "b1", "a2", "b2", "a3"),        # a column
                  ("a1", "a2", "b2", "a3", "c3"),        # one diagonal
                  ("a3", "a1", "b2", "a2", "c1")):       # the other
        result = game.result(play(game, *moves))
        assert (result.winner, result.reason) == (0, "3 in a row")


def test_the_second_player_wins_too_and_a_full_board_is_a_draw():
    game = make_game("kinarow")
    assert game.result(play(game, "a1", "b1", "a2", "b2", "c3", "b3")).winner == 1
    drawn = play(game, "a1", "b1", "c1", "b2", "a2", "c2", "b3", "a3", "c3")
    assert (game.result(drawn).winner, game.result(drawn).reason) == (None, "board full")
    assert game.to_move(drawn) is None and game.legal_moves(drawn) == []


def test_a_state_is_one_line_of_text():
    game = make_game("kinarow")
    state = play(game, "b2", "a3")
    assert game.encode(state) == "O../.X./... X"
    assert game.decode("O../.X./... X") == state


def test_with_gravity_a_move_is_a_column_and_the_disc_falls():
    game = make_game("kinarow", rows=6, cols=7, k=4, gravity=True)
    state = play(game, "d", "d", "d")
    assert game.pieces(state) == {"d1": "X", "d2": "O", "d3": "X"}
    assert game.legal_moves(state) == list("abcdefg")
    full = play(game, *"dddddd")
    assert "d" not in game.legal_moves(full)
    assert [zone.id for zone in game.board().zones] == list("abcdefg")


def test_four_in_a_row_on_the_long_board_is_won_along_a_diagonal_too():
    game = make_game("kinarow", rows=4, cols=9, k=4)
    state = play(game, "a1", "a2", "b2", "a3", "c3", "a4", "d4")
    assert game.result(state).winner == 0


@pytest.mark.parametrize("rules", [
    {"rows": 1}, {"cols": 27}, {"k": 1}, {"rows": 3, "cols": 3, "k": 4}, {"rows": 3.0},
    {"k": True}])
def test_a_board_that_cannot_be_played_is_refused(rules):
    with pytest.raises(ValueError, match="kinarow"):
        make_game("kinarow", **rules)


@pytest.mark.parametrize("text", [
    "", ".../.../...", ".../.../... Z", "..../.../... X", ".../... X", "..?/.../... X"])
def test_a_text_that_is_no_state_is_refused(text):
    with pytest.raises(ValueError, match="kinarow"):
        make_game("kinarow").decode(text)


def test_with_gravity_a_disc_in_the_air_is_no_state():
    game = make_game("kinarow", rows=2, cols=2, k=2, gravity=True)
    with pytest.raises(ValueError, match="nothing under"):
        game.decode("X./.. O")


def test_a_move_that_is_not_legal_is_refused():
    game = make_game("kinarow")
    state = play(game, "a1")
    for move in ("a1", "d4", "a", ""):
        with pytest.raises(ValueError, match="not a move"):
            game.apply(state, move)
