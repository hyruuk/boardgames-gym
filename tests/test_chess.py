"""Chess: python-chess's rules behind the game interface, and how its moves are entered."""

import pytest

from boardgames_gym.game import make_game
from boardgames_gym.testing.digest import make
from helpers import press, wait_for

KIWIPETE = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"


def perft(game, state, depth: int) -> int:
    """How many lines of ``depth`` moves start from ``state``."""
    if depth == 0:
        return 1
    return sum(perft(game, game.apply(state, move), depth - 1)
               for move in game.legal_moves(state))


def play(game, *moves: str):
    state = game.initial()
    for move in moves:
        state = game.apply(state, move)
    return state


def test_the_moves_are_those_of_chess_counted_from_two_known_positions():
    game = make_game("chess")
    assert [perft(game, game.initial(), depth) for depth in (1, 2, 3)] == [20, 400, 8902]
    # Castling, en passant, promotions and pins are all in this one.
    assert [perft(game, game.decode(KIWIPETE), depth) for depth in (1, 2)] == [48, 2039]


def test_a_state_is_its_fen_and_a_move_is_in_uci():
    game = make_game("chess")
    state = play(game, "e2e4", "c7c5", "g1f3")
    assert game.encode(state) == "rnbqkbnr/pp1ppppp/8/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2"
    assert game.encode(game.decode(game.encode(state))) == game.encode(state)
    assert game.to_move(state) == 1 and "d7d6" in game.legal_moves(state)
    assert game.move_label(state, "b8c6") == "Nc6"
    assert game.pieces(state)["f3"] == "wN" and game.pieces(state)["c5"] == "bP"
    assert "g1" not in game.pieces(state)


def test_a_state_is_not_changed_by_the_moves_played_from_it():
    game = make_game("chess")
    start = game.initial()
    game.apply(game.apply(start, "e2e4"), "e7e5")
    assert game.encode(start) == game.encode(game.initial()) and len(start.board.move_stack) == 0


def test_checkmate_stalemate_and_bare_kings_end_the_game():
    game = make_game("chess")
    mated = play(game, "f2f3", "e7e5", "g2g4", "d8h4")
    assert (game.result(mated).winner, game.result(mated).reason) == (1, "checkmate")
    assert game.to_move(mated) is None and game.legal_moves(mated) == []
    stale = game.decode("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    assert (game.result(stale).winner, game.result(stale).reason) == (None, "stalemate")
    bare = game.decode("8/8/4k3/8/8/3K4/8/8 w - - 0 1")
    assert game.result(bare).reason == "no side can mate"


def test_a_position_that_comes_three_times_is_a_draw_unless_draws_are_strict():
    shuffle = ("g1f3", "g8f6", "f3g1", "f6g8") * 2
    automatic = make_game("chess")
    assert automatic.result(play(automatic, *shuffle)).reason == "three times the same position"
    strict = make_game("chess", draws="strict")
    assert strict.result(play(strict, *shuffle)) is None
    assert strict.result(play(strict, *shuffle * 2)).reason == "five times the same position"
    fifty = automatic.decode("8/8/4k3/8/8/3K4/7R/8 w - - 100 80")
    assert automatic.result(fifty).reason == "50 moves"
    assert strict.result(strict.decode("8/8/4k3/8/8/3K4/7R/8 w - - 100 80")) is None


def test_a_move_is_entered_square_by_square_and_a_promotion_ends_with_a_choice():
    game = make_game("chess")
    start = game.initial()
    assert game.picks(start, "g1f3") == ("g1", "f3")
    promoting = game.decode("8/4P1k1/8/8/8/8/6K1/8 w - - 0 1")
    assert {game.picks(promoting, move) for move in game.legal_moves(promoting)
            if move.startswith("e7e8")} == {("e7", "e8", piece)
                                            for piece in ("queen", "rook", "bishop", "knight")}
    castling = game.decode("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    assert game.picks(castling, "e1g1") == ("e1", "g1") and "e1c1" in game.legal_moves(castling)
    assert game.move_label(castling, "e1g1") == "O-O"
    mark = game.mark_move(start, "e2e4")
    assert (mark.kind, mark.cells) == ("arrow", ("e2", "e4"))


def test_the_board_is_eight_by_eight_seen_from_blacks_side_by_black():
    board = make_game("chess").board()
    assert [cell.id for cell in board.cells[:8]] == ["a8", "b8", "c8", "d8", "e8", "f8", "g8", "h8"]
    assert board.cells[-1].id == "h1" and board.flip_for == (1,)
    assert make_game("chess").observation_space().shape == (12, 8, 8)
    white = make("Chess-v0", side="white")
    black = make("Chess-v0", side="black")
    for env in (white, black):
        env.reset(seed=0)
        wait_for(env, "response")
    spots = {side: {spot.id: (spot.x, spot.y) for spot in env.contents().spots}
             for side, env in (("white", white), ("black", black))}
    assert spots["white"]["a1"][1] > spots["white"]["a8"][1]      # a1 at the bottom for white
    assert spots["black"]["a1"][1] < spots["black"]["a8"][1]      # and at the top for black
    assert spots["black"]["a1"][0] > spots["black"]["h1"][0]


def test_a_pawn_is_promoted_with_an_option_button_in_the_env():
    env = make("Chess-v0", fen="8/4P1k1/8/8/8/8/6K1/8 w - - 0 1", reply_seconds=0.1)
    env.reset(seed=0)
    env.step([0] * 12)
    for button in env.presses("e7e8q")[:-1]:
        press(env, ("up", "down", "left", "right", "select", "back", "previous", "next")[button])
    assert env.sample()["picked"] == "e7 e8"
    assert [option.text for option in env.contents().options] == ["queen", "rook", "bishop",
                                                                 "knight"]
    assert press(env, "option4")["move"] == "e7e8n"


def test_a_chess960_start_and_its_castling():
    game = make_game("chess", chess960_index=0)
    assert game.encode(game.initial()).startswith("bbqnnrkr/pppppppp/8/8/8/8/PPPPPPPP/BBQNNRKR w")
    assert make_game("chess", chess960_index=518).encode(game.initial()) == game.encode(
        game.initial())
    usual = make_game("chess", chess960_index=518)
    assert usual.encode(usual.initial()).split(" ")[0] == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"


def test_a_game_starts_from_a_fen_when_it_is_given_one():
    game = make_game("chess", fen=KIWIPETE)
    assert game.encode(game.initial()) == KIWIPETE
    assert game.describe() == {"fen": KIWIPETE, "chess960_index": None, "draws": "automatic"}


@pytest.mark.parametrize("rules, message", [
    ({"fen": "not a fen"}, "no FEN"), ({"fen": "8/8/8/8/8/8/8/8 w - - 0 1"}, "no legal position"),
    ({"chess960_index": 960}, "chess960_index"), ({"chess960_index": True}, "chess960_index"),
    ({"draws": "never"}, "draws"), ({"fen": KIWIPETE, "chess960_index": 3}, "not both")])
def test_rules_that_cannot_be_played_are_refused(rules, message):
    with pytest.raises(ValueError, match=message):
        make_game("chess", **rules)


def test_a_move_that_is_not_legal_is_refused():
    game = make_game("chess")
    for move in ("e2e5", "e7e5", "nonsense", ""):
        with pytest.raises(ValueError, match="not a move"):
            game.apply(game.initial(), move)


def test_the_side_with_more_pieces_is_ahead_by_their_worth():
    game = make_game("chess")
    state = game.decode("4k3/8/8/8/8/8/8/R3K2Q w - - 0 1")
    assert game.evaluate(state, 0) == 14.0 and game.evaluate(state, 1) == -14.0


def test_a_mate_in_one_is_a_problem_of_any_format():
    mate = "6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1"
    problems = [
        {"id": "play", "position": mate, "line": ["a1a8"], "any_win": True},
        {"id": "choice", "format": "choice", "position": mate,
         "candidates": [{"move": "a1a7"}, {"move": "a1a8", "correct": True}]},
        {"id": "judge", "format": "judge", "position": mate, "question": "Is black in check?",
         "answer": False, "marks": ["g8"]},
        {"id": "locate", "format": "locate", "position": mate, "target": "a8"}]
    env = make("Chess-v0", problems=problems, feedback_seconds=0.0, reply_seconds=0.0)
    from boardgames_gym.testing.conformance import _attempt
    for index in range(4):
        assert _attempt(env, index, lambda env, _: env.solution())["outcome"] == "passed"
    env.reset(seed=1)
    assert env.contents().marks == (("arrow", ("a1", "a7"), "1"), ("arrow", ("a1", "a8"), "2"))
