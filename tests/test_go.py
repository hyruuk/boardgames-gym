"""Go's rules: captures, what may not be played, passes, the count and the dead stones,
capture-go, a state as text; and Go's own bots."""

import pytest

from boardgames_gym.bots.registry import make, resolve
from boardgames_gym.core.rng import Draws
from boardgames_gym.game import make_game
from boardgames_gym.games.go.playout import Points, Position, in_doubt, played_on, settled
from boardgames_gym.testing.digest import make as make_env
from helpers import IDLE, press, wait_for

GO = make_game("go", size=5)
#: Seven lines, each side alive with two eyes (a7 and a5; g7 and e6), and a white stone in
#: black's corner that black takes with b1.
SETTLED = (".XXOOO.", "XXXO.OO", ".XXOOOO", "XXXOOOO", "XXXOOOO", "XXXOOOO", "O.XOOOO")
#: The same with d4 empty: a point between the two sides, which is nobody's.
WITH_A_POINT_LEFT = (*SETTLED[:3], "XXX.OOO", *SETTLED[4:])
SEVEN = make_game("go", size=7, komi=0.5)


def position(*rows: str, turn: str = "X", ko: str = "-", passes: int = 0,
             captures: tuple[int, int] = (0, 0), moves: int = 0, game=GO):
    """The state whose rows, from the top, are ``rows``."""
    return game.decode(f"{'/'.join(rows)} {turn} {ko} {passes} {captures[0]} {captures[1]} "
                       f"{moves}")


def rows(game, state) -> list[str]:
    return game.encode(state).split(" ")[0].split("/")


def test_the_points_are_named_by_a_letter_with_no_i_and_a_row_from_the_bottom():
    board = make_game("go", size=19).board()
    names = [cell.id for cell in board.cells]
    assert names[0] == "a19" and names[18] == "t19" and names[-1] == "t1"
    assert "j10" in names and not any(name.startswith("i") for name in names)
    assert [tile.id for tile in board.tiles] == ["pass"] and board.style == "lines"
    assert len(names) == 361 and (board.cells[0].x, board.cells[0].y) == (0, 0)


@pytest.mark.parametrize("size, stars", [
    (19, {"d16", "k16", "q16", "d10", "k10", "q10", "d4", "k4", "q4"}),
    (13, {"d10", "k10", "g7", "d4", "k4"}), (9, {"c7", "g7", "e5", "c3", "g3"}), (7, set())])
def test_a_board_has_its_star_points(size, stars):
    cells = make_game("go", size=size).board().cells
    assert {cell.id for cell in cells if cell.mark == "star"} == stars


def test_black_moves_first_and_a_stone_stays_where_it_is_placed():
    state = GO.initial()
    assert GO.encode(state) == "...../...../...../...../..... X - 0 0 0 0"
    assert GO.to_move(state) == 0 and len(GO.legal_moves(state)) == 26
    assert GO.legal_moves(state)[0] == "a5" and GO.legal_moves(state)[-1] == "pass"
    state = GO.apply(state, "c3")
    assert GO.encode(state) == "...../...../..X../...../..... O - 0 0 0 1"
    assert GO.pieces(state) == {"c3": "X"} and "c3" not in GO.legal_moves(state)
    with pytest.raises(ValueError, match="'c3' is not a move"):
        GO.apply(state, "c3")
    with pytest.raises(ValueError, match="'i3' is not a move"):
        GO.apply(state, "i3")


def test_a_stone_with_no_liberty_left_is_captured():
    state = position(".....", "..X..", ".XO..", "..X..", ".....")
    after = GO.apply(state, "d3")
    assert rows(GO, after) == [".....", "..X..", ".X.X.", "..X..", "....."]
    assert after.captures == (1, 0) and after.ko is None       # four stones took it: no ko
    corner = position("OX...", ".....", ".....", ".....", ".....")
    assert rows(GO, GO.apply(corner, "a4"))[0] == ".X..."     # a corner has two liberties


def test_a_chain_is_captured_whole_and_several_chains_at_once():
    state = position(".XX..", "XOOX.", ".XO..", "..X..", ".....")
    after = GO.apply(state, "d3")
    assert rows(GO, after) == [".XX..", "X..X.", ".X.X.", "..X..", "....."]
    assert after.captures == (3, 0)
    two = position("O.OX.", "XXX..", ".....", ".....", ".....")
    after = GO.apply(two, "b5")
    assert rows(GO, after)[0] == ".X.X." and after.captures == (2, 0)


def test_a_stone_may_not_be_placed_with_no_liberty_unless_it_captures():
    eye = position(".X...", "X....", ".....", ".....", ".....", turn="O")
    assert "a5" not in GO.legal_moves(eye)
    with pytest.raises(ValueError, match="'a5' is not a move"):
        GO.apply(eye, "a5")
    filling = position("OO.X.", "XXX..", ".....", ".....", ".....", turn="O")
    assert "c5" not in GO.legal_moves(filling)                 # it would kill its own chain
    taking = position(".XO..", "XOO..", "OO...", ".....", ".....", turn="O")
    after = GO.apply(taking, "a5")                             # no liberty, but it captures
    assert rows(GO, after)[:2] == ["O.O..", ".OO.."] and after.captures == (0, 2)


def test_a_ko_may_not_be_taken_back_at_once_and_may_after_a_move_elsewhere():
    state = position(".XO..", "XO.O.", ".XO..", ".....", ".....")
    taken = GO.apply(state, "c4")                              # black takes b4
    assert rows(GO, taken)[1] == "X.XO." and taken.captures == (1, 0)
    assert GO.encode(taken).split(" ")[2] == "b4" and "b4" not in GO.legal_moves(taken)
    with pytest.raises(ValueError, match="'b4' is not a move"):
        GO.apply(taken, "b4")
    elsewhere = GO.apply(GO.apply(taken, "e1"), "a1")
    assert elsewhere.ko is None and "b4" in GO.legal_moves(elsewhere)
    back = GO.apply(elsewhere, "b4")                           # and now white takes back
    assert rows(GO, back)[1] == "XO.O." and back.ko == GO.decode(GO.encode(back)).ko
    assert GO.encode(back).split(" ")[2] == "c4"
    assert GO.apply(taken, "pass").ko is None                  # a pass lifts it too


def test_with_hints_the_points_where_no_stone_may_be_put_are_marked_and_no_other():
    def marked(text: str, move: str, **arguments) -> tuple:
        env = make_env("Go-v0", size=5, **arguments,
                       problems=[{"id": "p", "position": text, "line": [move]}])
        env.reset(seed=0)
        env.step(IDLE)
        return env.contents().targets, env.contents().blocked

    eye = ".X.../X..../...../...../..... O - 0 0 0 0"
    assert marked(eye, "c3", show_targets=True) == ((), ("a5",))    # no liberty there
    assert marked(eye, "c3") == ((), ())                            # the hints are off
    ko = ".XO../X.XO./.XO../...../..... O b4 0 1 0 1"
    assert marked(ko, "e1", show_targets=True) == ((), ("a5", "b4"))
    assert marked("...../...../...../...../..... X - 0 0 0 0", "c3",
                  show_targets=True) == ((), ())


def test_two_passes_end_the_game_and_the_area_is_counted_with_the_komi():
    game = make_game("go", size=5, komi=2.5, remove_dead=False)
    state = position("..X.O", "..X.O", "..XOO", "..XO.", "..XO.", game=game)
    assert game.result(state) is None
    once = game.apply(state, "pass")
    assert game.result(once) is None and once.passes == 1 and game.to_move(once) == 1
    ended = game.apply(once, "pass")
    result = game.result(ended)
    # Black: 5 stones and the 10 points on the left. White: 6 stones, the 2 points of its
    # corner, the komi. Both colours reach d5 and d4, so they are nobody's.
    assert (result.winner, result.reason, result.scores) == (0, "black 15, white 10.5",
                                                             (15.0, 10.5))
    assert game.legal_moves(ended) == [] and game.to_move(ended) is None
    with pytest.raises(ValueError, match="'pass' is not a move"):
        game.apply(ended, "pass")
    assert game.apply(game.apply(once, "a1"), "pass").passes == 1      # a stone between two


def test_a_point_that_both_colours_reach_is_nobodys_and_a_tie_is_a_draw():
    game = make_game("go", size=3, komi=0, remove_dead=False)
    state = position("X.O", "X.O", "X.O", passes=2, game=game)
    result = game.result(state)
    assert (result.winner, result.scores) == (None, (3.0, 3.0))
    assert game.result(position("XXX", "...", "...", passes=2, game=game)).scores == (9.0, 0.0)
    empty = game.result(position("...", "...", "...", passes=2, game=game))
    assert empty.scores == (0.0, 0.0) and empty.winner is None


def test_the_game_ends_at_its_move_limit():
    game = make_game("go", size=3, move_limit=4, remove_dead=False)
    assert game.describe()["move_limit"] == 4 and make_game("go", size=3).move_limit == 27
    state = game.initial()
    for move in ("a1", "c3", "b2"):
        state = game.apply(state, move)
        assert game.result(state) is None
    state = game.apply(state, "pass")
    assert game.result(state).reason == "black 2, white 8.5" and game.legal_moves(state) == []


def test_dead_stones_are_taken_off_before_the_count():
    state = position(*SETTLED, turn="O", game=SEVEN)
    ended = SEVEN.apply(SEVEN.apply(state, "pass"), "pass")
    result = SEVEN.result(ended)
    # Black: 17 stones, its two eyes, and the corner with the white stone that is dead.
    assert (result.winner, result.reason, result.scores) == (1, "black 21, white 28.5",
                                                             (21.0, 28.5))
    assert ended.stones == state.stones                        # the board is as it was left
    assert ended.area == "XXXOOOO" * 7
    assert SEVEN.counted(ended) == {"a7": "X", "g7": "O", "e6": "O", "a5": "X", "a1": "X",
                                    "b1": "X"}
    assert SEVEN.counted(state) == {} and SEVEN.decode(SEVEN.encode(ended)) == ended
    as_it_stands = make_game("go", size=7, komi=0.5, remove_dead=False)
    left = as_it_stands.apply(as_it_stands.apply(position(*SETTLED, turn="O",
                                                          game=as_it_stands), "pass"), "pass")
    assert as_it_stands.result(left).reason == "black 19, white 29.5"   # b1 is nobody's
    assert as_it_stands.counted(left) == {"a7": "X", "g7": "O", "e6": "O", "a5": "X"}


def test_a_pass_is_asked_with_the_count_it_would_leave():
    state = position(*SETTLED, game=SEVEN)
    assert SEVEN.confirm(state, "pass") and not SEVEN.confirm(state, "b1")
    assert SEVEN.question(state, "pass") == "pass? it stands at black 21, white 28.5"
    assert SEVEN.counted(state, "pass")["a1"] == "X"            # and shows what it counts
    assert SEVEN.question(SEVEN.initial(), "pass") == "pass? it stands at black 0, white 0.5"
    capture = make_game("go", size=5, capture_win=1)
    assert capture.question(capture.initial(), "pass") == "pass?"


def test_what_is_not_surely_dead_stays_and_counts_as_it_stands():
    game = make_game("go")
    # One black wall across the board, and a white stone below it with room to live.
    open_board = position(*["........."] * 4, "XXXXXXXXX", *["........."] * 3, "......O..",
                          turn="O", game=game)
    area = game.count(open_board)
    assert area[72:] == "......O.." and area[:45] == "X" * 45 and area[45:72] == "." * 27
    assert in_doubt(Points(9), open_board.stones, 1) > 40
    assert in_doubt(Points(7), "".join(SETTLED), 0) == 0
    assert in_doubt(Points(7), "".join(WITH_A_POINT_LEFT), 0) == 1


def test_the_games_played_on_follow_from_the_position_alone():
    board, stones = Points(7), "".join(SETTLED)
    ends = played_on(board, stones, 0, 20)
    assert ends == played_on(board, stones, 0, 20) and ends[0] == (20, 0) and ends[42] == (20, 0)
    assert settled(board, stones, 0) == "XXXOOOO" * 7
    assert settled(board, stones, 0, 0)[42:44] == "O."          # with no games, as it stands


def test_the_fast_board_plays_by_the_same_rules():
    for size in (3, 5, 7):
        game, board, draws = make_game("go", size=size), Points(size), Draws(size)
        for _ in range(6):
            state = game.initial()
            while game.result(state) is None:
                fast = game.position(state)
                legal = [move for move in game.legal_moves(state) if move != "pass"]
                assert legal == [game.point(place) for place in board.inside
                                 if fast.allowed(place)], game.encode(state)
                move = draws.choice([*legal, "pass"])
                after = game.apply(state, move)
                if move == "pass":
                    fast.pass_()
                else:
                    fast.play(board.inside[game._places[move]])
                assert (fast.stones(), fast.turn - 1, fast.passes) == (
                    after.stones, after.turn, after.passes), (game.encode(state), move)
                assert (None if not fast.ko else board.index[fast.ko]) == after.ko
                assert tuple(fast.captures[1:]) == after.captures
                assert fast.lead(game.komi) == game.evaluate(after, 0)
                state = after


def test_a_game_played_out_fills_no_eye_and_ends():
    board = Points(9)
    for seed in range(5):
        position_ = Position(board, "." * 81, 0)
        played: list[int] = []
        position_.play_out(Draws(seed), 243, None, played)
        assert position_.passes == 2 and len(played) < 243
        owners = position_.owners()
        # What is left empty is somebody's eye, or a point neither side can use.
        assert all(position_.points[place] or not position_.sensible(place)
                   for place in board.inside)
        assert owners.count(1) + owners.count(2) > 60
    captured = Position(board, "." * 81, 0)
    captured.play_out(Draws(1), 243, capture_win=1)
    # The game stops on the first capture, of however many stones, by one side.
    assert max(captured.captures) >= 1 and min(captured.captures[1:]) == 0
    assert captured.passes < 2


def test_in_capture_go_the_first_capture_wins():
    game = make_game("go", size=5, capture_win=1)
    state = position(".....", "..X..", ".XO..", "..X..", ".....", game=game)
    after = game.apply(state, "d3")
    assert (game.result(after).winner, game.result(after).reason) == (0, "capture")
    three = make_game("go", size=5, capture_win=3)
    assert three.result(position(".....", "..X..", ".XO..", "..X..", ".....", game=three,
                                 captures=(2, 0))) is None
    assert three.result(three.apply(position(".....", "..X..", ".XO..", "..X..", ".....",
                                             game=three, captures=(2, 0)), "d3")).winner == 0


def test_a_text_that_is_no_position_is_refused():
    for text, message in (
            ("...../...../...../..... X - 0 0 0 0", "its rows are 5 of 5"),
            ("...../...../...../...../....Q X - 0 0 0 0", "its rows are 5 of 5"),
            ("...../...../...../...../..... B - 0 0 0 0", "X or O moves"),
            ("...../...../...../...../..... X - 3 0 0 0", "the passes are 0 to 2"),
            ("...../...../...../...../..... X - 0 0 0", "it has the rows"),
            ("...../...../...../...../..... X z9 0 0 0 0", "the ko 'z9' is no empty point"),
            ("X..../...../...../...../..... X a5 0 0 0 0", "the ko 'a5' is no empty point"),
            ("OX.../X..../...../...../..... X - 0 0 0 0", "the stone on a5 has no liberty")):
        with pytest.raises(ValueError, match=message):
            GO.decode(text)
    with pytest.raises(ValueError, match="is not a position"):
        GO.decode(5)


@pytest.mark.parametrize("rules, message", [
    ({"size": 1}, "go size 1"), ({"size": 20}, "go size 20"), ({"size": 9.0}, "go size 9.0"),
    ({"komi": -1}, "go komi -1"), ({"komi": "7"}, "go komi '7'"),
    ({"capture_win": 0}, "go capture_win 0"), ({"move_limit": True}, "go move_limit True")])
def test_rules_that_cannot_be_played_are_refused(rules, message):
    with pytest.raises(ValueError, match=message):
        make_game("go", **rules)


def test_the_judgements_are_what_the_rules_say():
    state = position(".....", "..X..", ".XO..", "..X..", ".....")
    assert GO.judge(state, "capture_in_1") is True             # black takes c3 with d3
    assert GO.judge(state, "atari") is False                   # no black stone is in atari
    white = position(".....", "..X..", ".XO..", "..X..", ".....", turn="O")
    assert GO.judge(white, "atari") is True and GO.judge(white, "capture_in_1") is False
    assert GO.judge(GO.initial(), "capture_in_1") is False
    ko = GO.apply(position(".XO..", "XO.O.", ".XO..", ".....", "....."), "c4")
    assert GO.judge(ko, "capture_in_1") is False               # the one capture is the ko
    with pytest.raises(ValueError, match="go has no judgement 'ladder'"):
        GO.judge(state, "ladder")


def test_the_features_count_stones_points_to_play_and_chains_in_atari():
    state = position(".....", "..X..", ".XO..", "..X..", ".....")
    assert GO.features(state) == {"stones": 4, "legal": 21, "black": 1, "in_atari": 0,
                                  "can_capture": 1}
    white = position(".....", "..X..", ".XO..", "..X..", ".....", turn="O")
    assert GO.features(white)["in_atari"] == 1 and GO.features(white)["black"] == 0


def test_the_evaluation_is_the_lead_on_area_and_counts_captures_in_capture_go():
    game = make_game("go", size=3, komi=0.5)
    state = position("XXX", "...", "...", game=game)
    assert game.evaluate(state, 0) == 8.5 and game.evaluate(state, 1) == -8.5
    capture = make_game("go", size=3, komi=0.5, capture_win=3)
    ahead = position("XXX", "...", "...", game=capture, captures=(2, 1))
    assert capture.evaluate(ahead, 0) == 18.5


def test_a_bot_that_looks_ahead_captures_and_saves_its_stones():
    capture = make_game("go", size=5, capture_win=1)
    state = position(".....", "..X..", ".XO..", "..X..", ".....", game=capture)
    for spec in ("greedy", "alphabeta?depth=2", "mcts?playouts=200"):
        bot = make(resolve(spec, capture), capture)
        assert bot.choose(capture, state, 3) == "d3", spec
    white = position(".....", "..X..", ".XO..", "..X..", ".....", turn="O", game=capture)
    for spec in ("greedy", "alphabeta?depth=2", "mcts?playouts=200"):
        saving = make(resolve(spec, capture), capture)
        assert saving.choose(capture, white, 3) == "d3", spec  # the one way out of atari


def bots(game, *specs: str):
    return [make(resolve(spec, game), game) for spec in specs]


def test_gos_bots_take_what_is_dead_and_pass_when_nothing_is_left():
    for bot in bots(SEVEN, "greedy", "mcts?playouts=60"):
        for passes in (0, 1):
            black = position(*SETTLED, passes=passes, game=SEVEN)
            assert bot.choose(SEVEN, black, 5) == "b1"          # it takes the stone in atari
            white = position(*SETTLED, turn="O", passes=passes, game=SEVEN)
            assert bot.choose(SEVEN, white, 5) == "pass"        # its own eyes are all it has


def test_gos_bots_pass_once_the_other_side_has_and_the_count_is_theirs():
    easy, search = bots(SEVEN, "greedy", "mcts?playouts=60")
    after_a_pass = position(*WITH_A_POINT_LEFT, turn="O", passes=1, game=SEVEN)
    assert easy.choose(SEVEN, after_a_pass, 5) == search.choose(SEVEN, after_a_pass, 5) == "pass"
    first = position(*WITH_A_POINT_LEFT, turn="O", game=SEVEN)
    assert easy.choose(SEVEN, first, 5) == "d4"                 # the point that is left
    assert search.choose(SEVEN, first, 5) == "pass"             # it has won, and says so


def test_gos_bots_put_no_stone_in_an_eye_or_where_it_is_taken_at_once():
    game = make_game("go")
    for spec in ("greedy", "mcts?playouts=30"):
        bot = make(resolve(spec, game), game)
        for number in range(2):
            state = game.initial()
            while game.result(state) is None:
                move = bot.choose(game, state, 40 * number + state.moves)
                if move != "pass":
                    place = game._points.inside[game._places[move]]
                    assert game.position(state).sensible(place), (spec, game.encode(state), move)
                state = game.apply(state, move)
            assert state.passes == 2 and state.moves < 200, spec   # it ends, and by passes


def test_the_same_position_and_seed_give_a_bot_the_same_move():
    game = make_game("go")
    state = game.apply(game.apply(game.initial(), "e5"), "c3")
    for spec in ("greedy", "mcts?playouts=40"):
        first, second = bots(game, spec, spec)
        assert first.choose(game, state, 11) == second.choose(game, state, 11)
    with pytest.raises(ValueError, match="playouts"):
        resolve("mcts?playouts=0", game)


def test_a_pass_is_one_button_away_and_shows_the_count_before_it_is_played():
    env = make_env("Go-v0", opponent="greedy", side="black", reply_seconds=0.1,
                   feedback_seconds=0.1)
    env.reset(seed=0)
    env.step(IDLE)
    assert env.contents().keys == (("pass", "1"),)
    assert press(env, "option1")["events"] == "ask"
    scene = env.contents()
    assert scene.banner == "pass? it stands at black 0, white 7.5" and scene.keys == ()
    assert press(env, "back")["events"] == "cancel"             # not now
    press(env, "option1")
    assert press(env, "select")["move"] == "pass"
    sample = wait_for(env, "feedback")                          # the bot passes too
    assert (sample["outcome"], sample["reason"]) == ("lost", "black 0, white 7.5")
    assert env.contents().banner == "white wins: black 0, white 7.5"


def test_a_pass_of_the_other_side_is_said_and_the_end_shows_who_each_point_counts_for():
    line = [{"id": "end", "position": f"{'/'.join(WITH_A_POINT_LEFT)} X - 0 0 0 0",
             "line": ["b1", "pass", "d4"]}]
    env = make_env("Go-v0", size=7, komi=0.5, problems=line, reply_seconds=0.1)
    env.reset(seed=0)
    env.step(IDLE)
    for button in env.presses("b1"):
        action = IDLE.copy()
        action[button] = 1
        env.step(action)
        env.step(IDLE)
    wait_for(env, "response")
    assert env.contents().prompt == "white: pass. black to move"
    assert env.contents().counted == ()                         # nothing is counted yet
    ended = SEVEN.apply(SEVEN.apply(position(*SETTLED, turn="O", game=SEVEN), "pass"), "pass")
    env = make_env("Go-v0", size=7, komi=0.5, opponent="greedy", side="black")
    env.reset(seed=0)
    env.unwrapped._state = ended
    counted = dict(env.contents().counted)
    assert counted["a1"] == "stone:black" and counted["g7"] == "stone:white"
    assert len(counted) == 6
