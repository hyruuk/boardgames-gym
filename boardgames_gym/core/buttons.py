"""The twelve buttons every game is played with, and which of them count on a tick.

An action is ``MultiBinary(12)``: each button held or not during the tick. What a game obeys
is a *press*: a button going down while the env takes input. A direction or a cycle button
that stays down presses again after a delay, then at an interval.

Two rules keep a press from leaking between screens. Before its first tick the env takes every
button as held, so a button still down from the screen before counts for nothing until it is
let go. And a hold repeats only if its press was taken: a direction held through a closed
window does not start moving the cursor when the window opens.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

#: The buttons, by their index in an action.
BUTTONS = ("up", "down", "left", "right", "select", "back", "previous", "next",
           "option1", "option2", "option3", "option4")
UP, DOWN, LEFT, RIGHT, SELECT, BACK, PREVIOUS, NEXT, OPTION1, OPTION2, OPTION3, OPTION4 = range(12)
BUTTON_COUNT = len(BUTTONS)
#: The buttons that move the cursor, each with the direction it moves it in.
DIRECTIONS = {UP: "up", DOWN: "down", LEFT: "left", RIGHT: "right"}
#: The option buttons, first to fourth.
OPTIONS = (OPTION1, OPTION2, OPTION3, OPTION4)
#: The buttons that press again while they stay down.
REPEATING = (UP, DOWN, LEFT, RIGHT, PREVIOUS, NEXT)
#: The order one tick's presses are obeyed in: the cursor first, then the cycle, then back,
#: then what picks or answers.
ORDER = (UP, DOWN, LEFT, RIGHT, PREVIOUS, NEXT, BACK, SELECT, *OPTIONS)
#: Buttons that cancel each other when both are pressed on one tick.
_OPPOSITES = ((UP, DOWN), (LEFT, RIGHT), (PREVIOUS, NEXT))
#: How long a button has been down for, when its press was not taken.
_NOT_COUNTING = -1


@dataclass
class Buttons:
    """The memory that turns held buttons into presses.

    :ivar repeat_delay: ticks a repeating button stays down before it presses again.
    :ivar repeat_interval: ticks between its presses from then on; 0 for no repeat at all.
    :ivar held: each button, down or not on the tick before.
    :ivar since: ticks each button has been down for since its press was taken, or -1.
    """

    repeat_delay: int
    repeat_interval: int
    held: list[bool] = field(default_factory=lambda: [True] * BUTTON_COUNT)
    since: list[int] = field(default_factory=lambda: [_NOT_COUNTING] * BUTTON_COUNT)

    def read(self, action: Sequence[int], accept: bool) -> tuple[list[int], int]:
        """Take one tick's action.

        :param action: each button, down (not 0) or up (0).
        :param accept: whether the env takes input on this tick.
        :return: the buttons pressed, in :data:`ORDER`, and how many went down on a tick that
            took no input (presses made too early, or on a screen that takes none).
        """
        pressed, early = set(), 0
        for button in range(BUTTON_COUNT):
            down = bool(action[button])
            if not down:
                self.since[button] = _NOT_COUNTING
            elif not accept:
                early += not self.held[button]
                self.since[button] = _NOT_COUNTING
            elif not self.held[button]:
                pressed.add(button)
                self.since[button] = 0
            elif self.since[button] != _NOT_COUNTING:
                self.since[button] += 1
                if self._repeats(button):
                    pressed.add(button)
            self.held[button] = down
        for one, other in _OPPOSITES:
            if one in pressed and other in pressed:
                pressed -= {one, other}
        return [button for button in ORDER if button in pressed], int(early)

    def _repeats(self, button: int) -> bool:
        """Whether ``button``, held for ``since`` ticks, presses again on this one."""
        if button not in REPEATING or self.repeat_interval < 1:
            return False
        held_for = self.since[button] - self.repeat_delay
        return held_for >= 0 and held_for % self.repeat_interval == 0
