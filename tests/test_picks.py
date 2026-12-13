"""Entering moves with the buttons: the cursor, the picks, the cycle, the choices, "sure?"."""

import pytest

from boardgames_gym.core.picks import pick_tree, reading_order
from boardgames_gym.game import make_game
from boardgames_gym.render.layout import make_layout
from boardgames_gym.testing.digest import make
from helpers import IDLE, press, started, wait_for


def test_the_cursor_starts_in_the_middle_and_moves_a_cell_a_press():
    env = started("Go-v0", size=3)
    assert env.sample()["cursor"] == "b2"
    assert press(env, "up")["cursor"] == "b3"
    assert press(env, "left")["cursor"] == "a3"
    assert press(env, "left")["cursor"] == "a3"            # the edge: it stays
    sample = press(env, "down", "right")                   # both on one tick: a diagonal step
    assert (sample["cursor"], sample["events"]) == ("b2", "cursor cursor")


def test_select_on_a_cell_that_is_a_move_plays_it():
    env = started("Go-v0", size=3)
    sample = press(env, "select")
    assert (sample["move"], sample["move_by"], sample["events"]) == ("b2", "participant", "move")
    assert sample["position"] == ".../.X./... O - 0 0 0 1" and sample["phase"] == "reply"
    wait_for(env, "response")
    assert press(env, "select")["events"] == "illegal"     # b2 is taken


def test_next_and_previous_go_through_what_can_be_picked_in_reading_order():
    env = started("Go-v0", size=3)
    press(env, "select")
    wait_for(env, "response")
    taken = {cell for cell, _ in env.game.pieces(env.game.decode(env.sample()["position"])).items()}
    free = [cell for cell in ("a3", "b3", "c3", "a2", "b2", "c2", "a1", "b1", "c1")
            if cell not in taken]
    visited = [press(env, "next")["cursor"] for _ in range(len(free))]
    # From b2, which is taken, next goes to the first free point, then on; the tile under
    # the board comes last, and then it goes round.
    assert visited == free
    assert press(env, "next")["cursor"] == "pass"
    assert press(env, "next")["cursor"] == free[0]
    assert press(env, "previous")["cursor"] == "pass"
    assert press(env, "previous")["cursor"] == free[-1]


def test_on_a_zone_select_picks_the_column_from_any_of_its_cells():
    env = started("ToyDropWide-v0")
    press(env, "up")
    sample = press(env, "select")
    assert sample["move"] == "d" and sample["position"] == "-,-,-,X,-,-,- O"
    wait_for(env, "response")
    assert press(env, "next")["events"] == "cycle"
    assert env.sample()["cursor"][0] == "e"                # the next column, same row


def test_a_move_of_two_picks_and_back_takes_one_back():
    env = started("ToyPicks-v0")
    assert press(env, "select")["picked"] == "a2"
    assert press(env, "back")["events"] == "unpick"
    assert env.sample()["picked"] == ""
    assert press(env, "back")["events"] == ""              # nothing to take back
    press(env, "select")
    sample = press(env, "option2")
    assert (sample["move"], sample["position"]) == ("a2:big", "2,0,0,0 B 0")


def test_an_option_button_picks_a_tile_when_no_choice_is_open():
    env = started("ToyPicks-v0")
    assert env.contents().keys == (("pass", "1"),)         # the tile shows its button
    assert env.step(IDLE)[0]["options"].tolist() == [1, 0, 0, 0]
    sample = press(env, "option1")                         # no cell is picked: the pass
    assert (sample["asking"], sample["events"]) == ("pass", "ask")
    assert env.contents().keys == ()
    assert press(env, "option1")["move"] == "pass"
    env = started("ToyPicks-v0", option_labels=("A", "B", "X", "Y"))
    assert env.contents().keys == (("pass", "A"),)
    assert press(env, "option2")["events"] == "ignored"    # there is one tile only
    press(env, "select")
    assert env.contents().keys == ()                       # the choices have the buttons now
    assert press(env, "option3")["events"] == "ignored"    # two choices only
    assert env.sample()["picked"] == "a2"


def test_the_cycle_reaches_a_choice_which_select_then_picks():
    env = started("ToyPicks-v0")
    press(env, "select")
    assert press(env, "next")["focus"] == "small"
    assert press(env, "next")["focus"] == "big"
    assert press(env, "next")["focus"] == "small"
    assert [option.focused for option in env.contents().options] == [True, False]
    assert press(env, "select")["move"] == "a2:small"


def test_moving_the_cursor_lets_go_of_the_choice_the_cycle_stopped_on():
    env = started("ToyPicks-v0")
    press(env, "select")
    press(env, "next")
    assert press(env, "right")["focus"] == ""
    assert press(env, "select")["events"] == "illegal"     # b2 is not a choice


def test_a_move_that_asks_is_played_on_the_second_select_and_dropped_by_anything_else():
    env = started("ToyPicks-v0")
    press(env, "down")
    assert press(env, "down")["cursor"] == "pass"
    sample = press(env, "select")
    assert (sample["asking"], sample["events"], sample["move"]) == ("pass", "ask", "")
    assert env.contents().banner == "pass? 0 of 6 seeds are down"      # the game's own words
    assert env.contents().counted == tuple((cell, "stone:white")
                                           for cell in ("a2", "b2", "a1", "b1"))
    assert [(option.button, option.text) for option in env.contents().options] == [("1", "yes")]
    sample = press(env, "left")
    assert (sample["asking"], sample["events"], sample["picked"]) == ("", "cancel", "")
    press(env, "select")
    assert press(env, "select")["move"] == "pass"
    env = started("ToyPicks-v0")
    press(env, "down")
    press(env, "down")
    press(env, "select")
    assert press(env, "option1")["move"] == "pass"         # the first option says yes too


def test_a_board_turned_for_a_player_turns_the_cursors_directions_with_it():
    south = started("ToyPicks-v0", side="south")
    north = started("ToyPicks-v0", side="north")
    wait_for(north, "response")
    for env in (south, north):
        while env.sample()["cursor"] != "a2":
            press(env, "next")
    assert press(south, "right")["cursor"] == "b2"
    assert press(north, "right")["cursor"] == "a2"         # a2 is at the right edge, turned
    assert press(north, "left")["cursor"] == "b2"
    assert press(north, "up")["cursor"] == "b1"


def test_the_cursor_leaves_the_board_for_a_tile_only_downwards_and_comes_back_up():
    env = started("ToyPicks-v0")
    assert env.sample()["cursor"] == "a2"
    assert press(env, "left")["cursor"] == "a2"            # an edge: no jump to the tile
    press(env, "right")
    assert press(env, "right")["cursor"] == "b2"
    assert press(env, "down")["cursor"] == "b1"
    assert press(env, "down")["cursor"] == "pass"
    assert press(env, "down")["cursor"] == "pass"
    assert press(env, "right")["cursor"] == "pass"         # the only tile
    assert press(env, "up")["cursor"] == "b1"              # the nearest cell


def test_drawn_and_forced_moves_are_played_with_no_press_and_logged_as_such():
    env = make("ToyDice-v0", length=4, reply_seconds=0.1, feedback_seconds=0.1)
    movers, banners = [], set()
    for seed in range(12):
        env.reset(seed=seed)
        queue: list[int | None] = []
        for _ in range(3000):
            sample = env.sample()
            if sample["phase"] == "done":
                break
            if sample["phase"] == "response" and not queue:
                # A tick with no button down, then each press and its release.
                queue = [None] + [step for button in env.presses(env.legal_moves()[0])
                                  for step in (button, None)]
            action = IDLE.copy()
            if queue and (button := queue.pop(0)) is not None:
                action[button] = 1
            env.step(action)
            movers += env.sample()["move_by"].split()
            if env.sample()["phase"] == "reply":
                banners.add(env.contents().banner)
    assert set(movers) == {"participant", "bot", "chance", "forced"}
    assert banners == {"", "no choice: pass"}
    # A roll is played on the tick of the move before it: the die is on the screen at once.
    env.reset(seed=0)
    assert env.sample()["position"].endswith(("1", "2", "3")) and env.sample()["ply"] == 1


def test_a_game_whose_picks_clash_is_refused_with_what_clashes():
    game = make_game("toypicks")
    ranks = reading_order(game.board(), make_layout(game, game.board()))

    class SamePicks(type(game)):
        def picks(self, state, move):
            return ("a1",)

    class OneStartsAnother(type(game)):
        def picks(self, state, move):
            return ("a1",) if move == "pass" else ("a1", *move.split(":"))

    class NoSuchTarget(type(game)):
        def picks(self, state, move):
            return ("z9",)

    for broken, message in ((SamePicks, "both entered"), (OneStartsAnother, "start those of"),
                            (NoSuchTarget, "names no target")):
        with pytest.raises(ValueError, match=message):
            pick_tree(broken(), broken().initial(), ranks)
