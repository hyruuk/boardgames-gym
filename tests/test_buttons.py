"""Held buttons become presses: on the way down, while input is taken, and again while held."""

from boardgames_gym.core.buttons import (BACK, BUTTON_COUNT, DOWN, LEFT, NEXT, OPTION1, RIGHT,
                                         SELECT, UP, Buttons)


def held(*buttons: int) -> list[int]:
    return [int(button in buttons) for button in range(BUTTON_COUNT)]


def fresh(delay: int = 5, interval: int = 2) -> Buttons:
    """Buttons after a tick with none down: an episode's first tick takes them all as held."""
    buttons = Buttons(delay, interval)
    assert buttons.read(held(), True) == ([], 0)
    return buttons


def test_a_button_presses_when_it_goes_down_not_while_it_stays_down():
    buttons = fresh()
    assert buttons.read(held(SELECT), True) == ([SELECT], 0)
    assert buttons.read(held(SELECT), True) == ([], 0)
    assert buttons.read(held(), True) == ([], 0)
    assert buttons.read(held(SELECT), True) == ([SELECT], 0)


def test_a_button_down_when_the_episode_starts_counts_only_once_let_go():
    buttons = Buttons(5, 2)
    for _ in range(20):
        assert buttons.read(held(RIGHT), True) == ([], 0)
    assert buttons.read(held(), True) == ([], 0)
    assert buttons.read(held(RIGHT), True) == ([RIGHT], 0)


def test_a_held_direction_presses_again_after_the_delay_then_at_the_interval():
    buttons = fresh(delay=5, interval=2)
    pressed_on = [tick for tick in range(12) if buttons.read(held(LEFT), True)[0]]
    assert pressed_on == [0, 5, 7, 9, 11]


def test_only_directions_and_cycle_buttons_repeat():
    buttons = fresh(delay=2, interval=1)
    counts = {SELECT: 0, BACK: 0, OPTION1: 0, NEXT: 0}
    for _ in range(10):
        for button in buttons.read(held(*counts), True)[0]:
            counts[button] += 1
    assert counts == {SELECT: 1, BACK: 1, OPTION1: 1, NEXT: 9}


def test_no_repeat_at_all_with_an_interval_of_zero():
    buttons = fresh(delay=2, interval=0)
    assert sum(bool(buttons.read(held(UP), True)[0]) for _ in range(30)) == 1


def test_a_press_while_no_input_is_taken_is_early_and_starts_no_repeat():
    buttons = fresh(delay=2, interval=1)
    assert buttons.read(held(DOWN), False) == ([], 1)
    assert buttons.read(held(DOWN), False) == ([], 0)
    # The window opens with the button still down: it counts for nothing until let go.
    for _ in range(10):
        assert buttons.read(held(DOWN), True) == ([], 0)
    buttons.read(held(), True)
    assert buttons.read(held(DOWN), True) == ([DOWN], 0)


def test_a_hold_does_not_go_on_repeating_through_a_closed_window():
    buttons = fresh(delay=2, interval=1)
    assert buttons.read(held(UP), True) == ([UP], 0)
    assert buttons.read(held(UP), False) == ([], 0)
    for _ in range(10):
        assert buttons.read(held(UP), True) == ([], 0)


def test_one_ticks_presses_come_in_order_and_opposites_cancel():
    buttons = fresh()
    assert buttons.read(held(SELECT, OPTION1, BACK, NEXT, RIGHT, UP), True)[0] == [
        UP, RIGHT, NEXT, BACK, SELECT, OPTION1]
    buttons = fresh()
    assert buttons.read(held(UP, DOWN, LEFT), True)[0] == [LEFT]
