"""boardgames-play, without its window: the start menu, the app's screens, the command line."""

import json

import numpy as np
import pytest

from boardgames_gym.core.buttons import BUTTONS
from boardgames_gym.play import settings
from boardgames_gym.play.client import App, listing, main, parser, setup_from
from boardgames_gym.play.menu import Setup, StartMenu

IDLE = np.zeros(12, np.int8)


def row(menu: StartMenu, key: str):
    return next(row for row in menu.rows() if row.key == key)


def go_to(app_or_menu, key: str) -> None:
    """Bring the menu to the row ``key``."""
    menu = getattr(app_or_menu, "menu", app_or_menu)
    for _ in range(40):
        if menu.rows()[menu.position].key == key:
            return
        menu.move(1)
    raise AssertionError(f"no row {key}")


def press_button(app: App, name: str) -> None:
    action = IDLE.copy()
    action[BUTTONS.index(name)] = 1
    app.tick(action)
    app.tick(IDLE)


# ---- the start menu ----------------------------------------------------------------------


def test_the_menu_offers_every_env_and_the_rows_follow_from_what_is_chosen():
    menu = StartMenu({"game": "Chess-v0"})
    assert [row.key for row in menu.rows()] == [
        "game", "rule:draws", "play", "opponent", "side", "show_targets", "fullscreen", "start"]
    assert row(menu, "play").values == ("a game", "problems")
    assert row(menu, "side").values == ("white", "black", "random")
    assert row(StartMenu({"game": "Gomoku-v0"}), "play").values == ("a game",)   # no pack
    chess_problems = StartMenu({"game": "Chess-v0", "play": "problems"})
    assert "mate-in-1-choice" in row(chess_problems, "pack").values
    assert {"TicTacToe-v0", "ConnectFour-v0", "Chess-v0"} <= set(row(menu, "game").values)
    menu = StartMenu({"game": "ConnectFour-v0", "play": "problems"})
    assert [row.key for row in menu.rows()][5:13] == [
        "play", "pack", "order", "time limit", "fixation", "on_fail", "on_wrong", "feedback"]
    assert row(menu, "pack").values == ("connectfour",)
    assert row(menu, "rule:gravity").shown == "on" and row(menu, "rule:rows").shown == "6"


def test_a_game_offers_opponents_of_its_own_and_starts_on_the_middle_one(monkeypatch):
    monkeypatch.setenv("BOARDGAMES_KATAGO", "no-such-katago")   # as on a computer with none
    go = StartMenu({"game": "Go-v0"})
    assert row(go, "opponent").values[:4] == ("random", "greedy", "mcts?playouts=300",
                                              "mcts?playouts=1000")
    assert row(go, "opponent").values[4:] == tuple(
        f"katago?rank={rank}" for rank in ("20k", "15k", "10k", "5k", "1d"))
    assert row(go, "opponent").shown == "mcts?playouts=1000"    # the nearest that can play
    assert row(go, "rule:remove_dead").shown == "on"
    assert row(StartMenu({"game": "ConnectFour-v0"}), "opponent").shown == "alphabeta?depth=2"
    kept = StartMenu({"game": "Go-v0", "opponent": "mcts?playouts=1000"})
    assert kept.setup().arguments["opponent"] == "mcts?playouts=1000"


def test_a_rule_starts_on_what_the_env_plays_with():
    go = StartMenu({"game": "Go-v0"})
    assert (row(go, "rule:size").shown, row(go, "rule:komi").shown) == ("9", "7.5")
    assert go.setup().arguments["size"] == 9
    capture = StartMenu({"game": "CaptureGo-v0"})
    assert (row(capture, "rule:size").shown, row(capture, "rule:capture_win").shown) == (
        "7", "1")
    assert StartMenu({"game": "Go-v0", "rule:size": 13}).setup().arguments["size"] == 13


def test_moving_and_changing_go_round_and_keep_the_position():
    menu = StartMenu({"game": "TicTacToe-v0"})
    menu.move(-1)
    assert menu.rows()[menu.position].key == "start"
    menu.move(1)
    assert menu.position == 0
    games = row(menu, "game").values
    menu.change(-1)
    assert row(menu, "game").value == games[games.index("TicTacToe-v0") - 1]
    go_to(menu, "start")
    menu.change(1)                                                  # nothing to change there
    assert menu.rows()[menu.position].key == "start"


def test_a_value_is_written_as_a_player_reads_it():
    menu = StartMenu({"game": "TicTacToe-v0", "play": "problems", "fixation": [1.0, 3.0],
                      "time limit": 10.0})
    assert row(menu, "fixation").shown == "1 to 3 s" and row(menu, "time limit").shown == "10 s"
    assert row(menu, "show_targets").shown == "off"
    assert row(StartMenu({"play": "problems", "game": "TicTacToe-v0"}), "time limit").shown == (
        "none")


def test_the_setup_is_what_the_rows_say():
    game = StartMenu({"game": "ConnectFour-v0", "opponent": "mcts?playouts=200",
                      "side": "white", "show_targets": True, "fullscreen": True}).setup()
    assert game == Setup("ConnectFour-v0", {
        "rows": 6, "cols": 7, "k": 4, "gravity": True, "show_targets": True,
        "opponent": "mcts?playouts=200", "side": "white"}, fullscreen=True)
    assert not game.problems and game.title() == "ConnectFour-v0 against mcts?playouts=200"
    problems = StartMenu({"game": "TicTacToe-v0", "play": "problems", "order": "shuffle",
                          "time limit": 10.0, "fixation": [1.0, 3.0], "on_fail": "retry",
                          "feedback": "solution"}).setup()
    assert problems.arguments == {
        "rows": 3, "cols": 3, "k": 3, "gravity": False, "show_targets": False,
        "problems": "tictactoe", "order": "shuffle", "response_seconds": 10.0,
        "fixation_seconds": (1.0, 3.0), "on_wrong": "fail", "feedback": "solution"}
    assert problems.problems and problems.on_fail == "retry"
    assert problems.title() == "TicTacToe-v0: problems of tictactoe"


def test_rules_that_cannot_be_played_are_said_and_not_started():
    menu = StartMenu({"game": "TicTacToe-v0", "rule:k": 6})
    assert "no board of 3 rows" in menu.problem
    assert [row.key for row in menu.rows()][-3:] == ["show_targets", "fullscreen", "start"]
    with pytest.raises(ValueError, match="no board of 3 rows"):
        menu.setup()
    # Rules that are not the pack's leave no pack to play.
    assert row(StartMenu({"game": "TicTacToe-v0", "rule:rows": 4}), "play").values == (
        "a game",)


def test_what_is_chosen_is_kept_as_plain_data_and_taken_back():
    menu = StartMenu({"game": "FourInARow-v0", "play": "problems", "fixation": [1.0, 3.0],
                      "no such row": 1, "opponent": "nobody"})
    kept = json.loads(json.dumps(menu.chosen()))
    assert kept["fixation"] == [1.0, 3.0] and "no such row" not in kept
    assert StartMenu(kept).setup() == menu.setup()
    # A choice that is no longer offered falls back on the row's default.
    assert row(StartMenu({"game": "ConnectFour-v0", "opponent": "nobody"}),
               "opponent").value == "alphabeta?depth=2"


def test_settings_are_written_and_read_and_a_broken_file_is_said_and_left(tmp_path, capsys):
    path = tmp_path / "deep" / "play.json"
    assert settings.load(path) == {}
    settings.save({"game": "Chess-v0", "fixation": [1.0, 3.0]}, path)
    assert settings.load(path) == {"game": "Chess-v0", "fixation": [1.0, 3.0]}
    path.write_text("{not json")
    assert settings.load(path) == {} and "is not read" in capsys.readouterr().err
    path.write_text("[1, 2]")
    assert settings.load(path) == {} and "table of choices" in capsys.readouterr().err
    assert settings.settings_path().name == "play.json"


# ---- the app -----------------------------------------------------------------------------


def test_the_menu_starts_a_game_and_esc_pauses_it():
    app = App(saved={"game": "TicTacToe-v0", "opponent": "random"})
    assert app.screen == "menu" and app.picture().get_size() == (1024, 768)
    app.press("down")
    app.press("select")                                             # select changes a row
    assert row(app.menu, "rule:rows").value == 4
    app.press("left")
    go_to(app, "start")
    app.press("select")
    assert app.screen == "playing" and app.title() == (
        "boardgames-play: TicTacToe-v0 against random")
    app.tick(IDLE)
    press_button(app, "select")
    assert app.env.unwrapped.sample()["ply"] == 1
    app.press("up")                                                 # no key of the menus now
    app.press("back")
    assert app.screen == "paused" and app.pause_rows() == [
        "Resume", "Start over", "Back to the menu", "Quit"]
    app.tick(IDLE)
    assert app.env.unwrapped.sample()["ply"] == 1                   # paused: nothing ticks
    app.press("back")
    assert app.screen == "playing"
    app.press("back")
    app.press("down")
    app.press("select")                                             # start over
    assert app.screen == "playing" and app.env.unwrapped.sample()["ply"] == 0
    app.press("back")
    app.press("up")
    app.press("select")                                             # quit, from the top, up
    assert app.done
    app.leave()


def test_the_window_lives_while_a_bot_searches():
    endless = Setup("ConnectFour-v0", {"opponent": "mcts?playouts=100000", "side": "black",
                                       "reply_seconds": 0.1}, "next", 0, False)
    app = App(endless)
    try:
        assert not app.thinking()
        app.tick(IDLE)
        press_button(app, "select")                      # the participant's move
        for _ in range(200):                             # none of these ticks waits
            app.tick(IDLE)
        sample = app.env.unwrapped.sample()
        assert app.thinking() and sample["phase"] == "reply" and sample["ply"] == 1
        assert app.picture().get_size() == (1024, 768)   # and says that the bot thinks
        app.press("back")                                # Esc still pauses
        assert app.screen == "paused" and not app.thinking()
        app.press("back")
        assert app.screen == "playing"
    finally:
        app.leave()                                      # and leaving does not wait
    assert app.screen == "menu"


def test_a_setup_that_the_env_refuses_is_said_in_the_menu():
    app = App(saved={"game": "TicTacToe-v0", "rule:k": 6})
    go_to(app, "start")
    app.press("select")
    assert app.screen == "menu" and "no board of 3 rows" in app.message
    app.press("up")
    assert app.message == ""


def test_a_game_that_ends_offers_another_or_the_menu():
    app = App(Setup("TicTacToe-v0", {"opponent": "greedy", "feedback_seconds": 0.1,
                                    "reply_seconds": 0.05}))
    for _ in range(5000):
        if app.screen != "playing":
            break
        env = app.env.unwrapped
        if env.sample()["phase"] == "response":
            for button in env.presses(env.legal_moves()[0]):
                press_button(app, BUTTONS[button])
        else:
            app.tick(IDLE)
    assert app.screen == "over" and app.env.unwrapped.sample()["outcome"] in ("won", "lost",
                                                                              "draw")
    app.press("select")
    assert app.screen == "playing" and app.env.unwrapped.sample()["ply"] <= 1
    app.press("back")
    app.press("back")
    assert app.screen == "playing"
    app.leave()
    assert app.screen == "menu" and app.env is None


def test_problems_follow_each_other_and_keys_go_from_one_to_another():
    app = App(Setup("TicTacToe-v0", {"problems": "tictactoe", "feedback_seconds": 0.05}))
    problem = lambda: app.env.unwrapped.sample()["problem"]         # noqa: E731
    assert problem() == "tictactoe/win-001"
    app.tick(IDLE)
    env = app.env.unwrapped
    for button in env.presses(env.solution()):
        press_button(app, BUTTONS[button])
    for _ in range(20):
        app.tick(IDLE)
    assert problem() == "tictactoe/win-002" and app.results == [
        {"problem": "tictactoe/win-001", "outcome": "passed", "reason": "solved"}]
    app.press("next")
    assert problem() == "tictactoe/win-003"
    app.press("previous")
    app.press("previous")
    assert problem() == "tictactoe/win-001"
    app.press("again")
    assert problem() == "tictactoe/win-001" and app.env.unwrapped.sample()["tick"] == 0
    app.press("back")
    assert app.pause_rows() == ["Resume", "Start over", "Next problem", "Previous problem",
                                "Back to the menu", "Quit"]
    app.leave()


def test_with_retry_a_failed_problem_comes_again():
    app = App(Setup("TicTacToe-v0", {"problems": "tictactoe", "response_seconds": 0.1,
                                    "feedback_seconds": 0.0}, on_fail="retry"))
    for _ in range(30):
        app.tick(IDLE)
    assert app.env.unwrapped.sample()["problem"] == "tictactoe/win-001"
    assert len(app.results) >= 2 and {result["reason"] for result in app.results} == {"timeout"}
    app.leave()


def test_an_experiment_plays_the_pack_once_through_and_is_done():
    app = App(Setup("TicTacToe-v0", {"problems": "tictactoe", "response_seconds": 0.05,
                                    "feedback_seconds": 0.0}), experiment=True)
    app.press("next")                                               # no key skips a problem
    assert app.env.unwrapped.sample()["problem"] == "tictactoe/win-001"
    for _ in range(100_000):
        if app.done:
            break
        app.tick(IDLE)
    assert app.screen == "summary" and len(app.results) == 108
    assert [result["problem"] for result in app.results[:2]] == [
        "tictactoe/win-001", "tictactoe/win-002"]
    assert app.picture().get_size() == (1024, 768)
    app = App(Setup("TicTacToe-v0", {}), experiment=True)
    app.press("back")                                               # Esc quits an experiment
    assert app.done


# ---- the command line --------------------------------------------------------------------


def test_the_flags_say_what_is_played():
    options = parser().parse_args([
        "--game", "ConnectFour-v0", "--problems", "connectfour", "--order", "shuffle",
        "--response-seconds", "8", "--fixation-seconds", "1", "3", "--on-fail", "retry",
        "--seed", "216", "--show-targets", "--rule", "k=4", "--rule", "gravity=true"])
    assert setup_from(options) == Setup("ConnectFour-v0", {
        "k": 4, "gravity": True, "problems": "connectfour", "order": "shuffle",
        "response_seconds": 8.0, "fixation_seconds": [1.0, 3.0], "show_targets": True},
        on_fail="retry", seed=216)
    game = setup_from(parser().parse_args(["--game", "Chess-v0", "--opponent", "greedy",
                                           "--side", "1", "--rule", "draws=strict"]))
    assert game.arguments == {"draws": "strict", "opponent": "greedy", "side": 1}
    assert setup_from(parser().parse_args([])) is None
    with pytest.raises(SystemExit):
        parser().parse_args(["--rule", "nonsense"])


def test_the_listing_names_the_games_their_packs_and_the_opponents(capsys):
    assert "ConnectFour-v0     kinarow    packs: connectfour" in listing()
    assert "opponents: alphabeta, greedy, mcts, random" in listing()
    main(["--list"])
    assert "Chess-v0" in capsys.readouterr().out


def test_the_window_opens_plays_some_ticks_and_writes_the_results(tmp_path, monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    results = tmp_path / "results.json"
    main(["--experiment", "--game", "TicTacToe-v0", "--problems", "tictactoe",
          "--response-seconds", "0.05", "--feedback-seconds", "0", "--ticks", "40",
          "--results", str(results)])
    written = json.loads(results.read_text())
    assert written["setup"] == "TicTacToe-v0: problems of tictactoe"
    assert len(written["attempts"]) >= 5 and written["attempts"][0]["reason"] == "timeout"


def test_what_cannot_be_played_stops_the_command_with_why(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    with pytest.raises(SystemExit, match="no bot 'nobody'"):
        main(["--game", "TicTacToe-v0", "--opponent", "nobody", "--ticks", "1"])
    with pytest.raises(SystemExit):
        main(["--experiment"])
