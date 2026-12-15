"""Play in a window: a game against a bot, or the problems of a pack.

    boardgames-play                              the start menu
    boardgames-play --game Chess-v0              straight into a game, with the flags given
    boardgames-play --game Chess-v0 --problems mate-in-1
    boardgames-play --list                       the games, their packs and the opponents
    boardgames-play --experiment --game ...      the flags alone: no menu, nothing kept

The start menu chooses the game and the rules it lets a menu change, then a game against a bot
(which one, and which side is the player's) or the problems of one of the game's packs (their
order, a time limit, a cross before each, what follows a fail), and remembers the choices. The
window plays the env that people and agents play: the keys below hold its twelve buttons, and
nothing else touches the game.

================  ==========================  ==========================
button            keyboard                    controller
================  ==========================  ==========================
cursor            arrows, or W A S D          left stick, or the D-pad
select            Space, or Enter             A
back              Backspace                   B, or Back
previous / next   Q / E, or , / .             the two shoulder buttons
options 1 to 4    1 2 3 4                     A B X Y, while they are shown
pause             Esc                         Start
================  ==========================  ==========================

In the pause menu and between episodes, the cursor keys choose and select confirms. With
problems, N and P go to the next and the previous one and R starts the attempt over. F11
switches between a window and the whole screen.

``--experiment`` is for sessions that must run the same on every computer: the flags say
everything, no settings file is read or written, problems are played once through in their
order with no key to skip or repeat one, and the window closes at the end. ``--results FILE``
writes each attempt's outcome as JSON.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any

import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import gymnasium  # noqa: E402
import pygame  # noqa: E402
from pygame._sdl2 import controller as sdl_controller  # noqa: E402

from ..bots.registry import GENERIC_BOTS  # noqa: E402
from ..core.buttons import (BACK, BUTTON_COUNT, DOWN, LEFT, NEXT, OPTIONS, PREVIOUS,  # noqa: E402
                            RIGHT, SELECT, UP)
from ..game import envs, make_game  # noqa: E402
from ..problems.files import packs_for  # noqa: E402
from ..problems.program import Program, Run  # noqa: E402
from ..render.draw import (BACKGROUND, CANDIDATE, DIM_TEXT, INK, PANEL, PANEL_EDGE,  # noqa: E402
                           TEXT)
from ..render.fonts import Fonts  # noqa: E402
from ..render.layout import FRAME_SIZE  # noqa: E402
from ..render.shapes import Patches, Pen, rect  # noqa: E402
from .menu import Row, Setup, StartMenu, against  # noqa: E402
from .settings import load, save  # noqa: E402

#: The keys that hold each button.
KEYS = {
    UP: (pygame.K_UP, pygame.K_w), DOWN: (pygame.K_DOWN, pygame.K_s),
    LEFT: (pygame.K_LEFT, pygame.K_a), RIGHT: (pygame.K_RIGHT, pygame.K_d),
    SELECT: (pygame.K_SPACE, pygame.K_RETURN, pygame.K_KP_ENTER), BACK: (pygame.K_BACKSPACE,),
    PREVIOUS: (pygame.K_q, pygame.K_COMMA), NEXT: (pygame.K_e, pygame.K_PERIOD),
    OPTIONS[0]: (pygame.K_1, pygame.K_KP1), OPTIONS[1]: (pygame.K_2, pygame.K_KP2),
    OPTIONS[2]: (pygame.K_3, pygame.K_KP3), OPTIONS[3]: (pygame.K_4, pygame.K_KP4),
}
#: The controller's buttons that hold each button, whatever is on the screen.
PAD_BUTTONS = {
    UP: (pygame.CONTROLLER_BUTTON_DPAD_UP,), DOWN: (pygame.CONTROLLER_BUTTON_DPAD_DOWN,),
    LEFT: (pygame.CONTROLLER_BUTTON_DPAD_LEFT,), RIGHT: (pygame.CONTROLLER_BUTTON_DPAD_RIGHT,),
    BACK: (pygame.CONTROLLER_BUTTON_BACK,),
    PREVIOUS: (pygame.CONTROLLER_BUTTON_LEFTSHOULDER,),
    NEXT: (pygame.CONTROLLER_BUTTON_RIGHTSHOULDER,),
}
#: A B X Y: select and back, or the four options while options are on the screen.
_FACE = (pygame.CONTROLLER_BUTTON_A, pygame.CONTROLLER_BUTTON_B, pygame.CONTROLLER_BUTTON_X,
         pygame.CONTROLLER_BUTTON_Y)
#: A stick holds a direction past this share of its travel.
STICK_HELD = 0.5
_AXIS_MAXIMUM = 32767
#: How far behind the loop may fall before it stops catching up (s).
_GIVE_UP_SECONDS = 0.1
DIM, CHOSEN = DIM_TEXT, CANDIDATE
#: The row a menu is on, and what a refusal is written in.
ROW_ON, REFUSED = (70, 74, 86), (232, 122, 92)


class App:
    """The window's state, apart from the window: the menu, the env being played, a pause.

    It is driven by :meth:`press` (a key of the menus) and :meth:`tick` (the buttons held
    during one tick), and says what to show with :meth:`picture`; so it is tested with no
    window at all.

    :param setup: what to play at once; None for the start menu.
    :param experiment: whether the flags alone say what is played (see the module).
    :param saved: the choices the menu starts from.
    """

    def __init__(self, setup: Setup | None = None, experiment: bool = False,
                 saved: dict[str, Any] | None = None, option_labels: tuple[str, ...] = (
                     "1", "2", "3", "4"), fps: int = 60) -> None:
        self.menu = StartMenu(saved)
        self.experiment, self.fps, self.option_labels = experiment, fps, option_labels
        self.setup: Setup | None = None
        self.env: gymnasium.Env | None = None
        self.run: Run | None = None
        self.screen = "menu"            # menu | playing | paused | over | summary
        self.done = False
        self.message = ""
        self.results: list[dict[str, Any]] = []
        self._pause_at = 0
        self._episodes = 0
        self._terminated = False
        self._painter = _Texts()
        if setup is not None:
            self.start(setup)

    # ---- what is played ----------------------------------------------------------------

    def start(self, setup: Setup) -> None:
        """Make the env that ``setup`` asks for and start its first episode.

        :raises ValueError: the env refuses what the setup asks for.
        """
        self.leave()
        arguments = {**setup.arguments, "fps": self.fps, "option_labels": self.option_labels}
        env = gymnasium.make(setup.env_id, render_mode="rgb_array", **arguments)
        self.env, self.setup, self.run, self._episodes = env, setup, None, 0
        pack = env.unwrapped.pack
        if pack is not None:
            self.run = Run(Program(on_fail=setup.on_fail, seed=setup.seed, shuffle=False,
                                   attempts=None if setup.on_fail == "retry" else 1), pack)
        self.results = []
        self._reset()
        self.screen = "playing"

    def leave(self) -> None:
        """Leave what is played for the start menu."""
        if self.env is not None:
            self.env.close()
        self.env, self.setup, self.run, self.screen = None, None, None, "menu"

    def _reset(self) -> None:
        """Start the next episode: the next game, or the attempt the run is at."""
        if self.run is not None:
            # The pack's own order (the env's ``order``) decides which problem a place is.
            self.env.reset(seed=self.setup.seed + self.run.position
                           + self.run.round * len(self.run.pack.problems))
        else:
            self.env.reset(seed=self.setup.seed + self._episodes)
        self._terminated = False

    # ---- one tick ----------------------------------------------------------------------

    def tick(self, held: np.ndarray) -> None:
        """Step what is played by one tick, with the buttons ``held``."""
        if self.screen != "playing" or self.env is None:
            return
        if self._terminated:
            self._after_the_episode()
            return
        if self.thinking():
            return      # the env's time stands still, and the window lives on
        _, _, self._terminated, _, info = self.env.step(held)
        if self._terminated and self.run is not None:
            self.results.append({key: info[key] for key in ("problem", "outcome", "reason")})
            self.run.record(info["outcome"], info["reason"])

    def thinking(self) -> bool:
        """Whether a bot's move is due and not worked out yet: nothing is stepped until it
        is."""
        return (self.screen == "playing" and self.env is not None and not self._terminated
                and self.env.unwrapped.thinking())

    def _after_the_episode(self) -> None:
        self._episodes += 1
        if self.run is None:
            self.screen = "over"
        elif self.run.finished:
            self.screen = "summary"
            self.done = self.experiment
        else:
            self._reset()

    # ---- the keys of the menus ---------------------------------------------------------

    def press(self, key: str) -> None:
        """Take a key of the menus: ``up``, ``down``, ``left``, ``right``, ``select``,
        ``back`` (Esc), or in problems ``next``, ``previous``, ``again``."""
        getattr(self, f"_press_in_{self.screen}")(key)

    def _press_in_menu(self, key: str) -> None:
        self.message = ""
        if key in ("up", "down"):
            self.menu.move(-1 if key == "up" else 1)
        elif key in ("left", "right"):
            self.menu.change(-1 if key == "left" else 1)
        elif key == "back":
            self.done = True
        elif key == "select":
            row = self.menu.rows()[self.menu.position]
            if row.key != "start":
                self.menu.change(1)
                return
            try:
                self.start(self.menu.setup())
            except (ValueError, RuntimeError, gymnasium.error.Error) as error:
                self.message = str(error)

    def _press_in_playing(self, key: str) -> None:
        if key == "back":
            if self.experiment:
                self.done = True
            else:
                self.screen, self._pause_at = "paused", 0
        elif self.run is not None and not self.experiment and key in ("next", "previous",
                                                                     "again"):
            self.run.step({"next": 1, "previous": -1, "again": 0}[key])
            if self.run.finished:
                self.screen = "summary"
            else:
                self._reset()

    def pause_rows(self) -> list[str]:
        """What the pause menu offers."""
        problems = ["Next problem", "Previous problem"] if self.run is not None else []
        return ["Resume", "Start over", *problems, "Back to the menu", "Quit"]

    def _press_in_paused(self, key: str) -> None:
        rows = self.pause_rows()
        if key in ("up", "down"):
            self._pause_at = (self._pause_at + (-1 if key == "up" else 1)) % len(rows)
        elif key == "back":
            self.screen = "playing"
        elif key == "select":
            chosen = rows[self._pause_at]
            self.screen = "playing"
            if chosen == "Start over":
                self._reset()
            elif chosen in ("Next problem", "Previous problem"):
                self._press_in_playing("next" if chosen.startswith("Next") else "previous")
            elif chosen == "Back to the menu":
                self.leave()
            elif chosen == "Quit":
                self.done = True

    def _press_in_over(self, key: str) -> None:
        if key == "select":
            self._reset()
            self.screen = "playing"
        elif key == "back":
            self.leave()

    def _press_in_summary(self, key: str) -> None:
        if key in ("select", "back"):
            self.leave()

    # ---- what the window shows ---------------------------------------------------------

    def title(self) -> str:
        return "boardgames-play" + (f": {self.setup.title()}" if self.setup else "")

    def picture(self) -> pygame.Surface:
        """What the window shows now, at the size of a frame."""
        if self.screen == "menu":
            return self._painter.menu(self.menu, self.message)
        frame = self.env.render()
        surface = pygame.image.frombuffer(frame.tobytes(), frame.shape[1::-1], "RGB").copy()
        if self.screen == "paused":
            keys = [[("arrows", "cursor"), ("Space", "select"), ("Backspace", "back")],
                    [("Q / E", "previous / next"), ("1 2 3 4", "options"),
                     ("F11", "whole screen")]]
            if self.run is not None:
                keys.append([("N / P", "next / previous problem"),
                             ("R", "start the attempt over")])
            self._painter.panel(surface, "Paused", self.pause_rows(), self._pause_at, [
                *keys, [("up / down", "choose"), ("select", "confirm"), ("Esc", "resume")]])
        elif self.screen == "over":
            self._painter.line(surface, "", [("select", "play again"),
                                             ("Esc", "back to the menu")])
        elif self.screen == "summary":
            passed = sum(result["outcome"] == "passed" for result in self.results)
            self._painter.panel(surface, f"{passed} of {len(self.results)} attempts passed",
                                [], -1, [[("select", "back to the menu")]])
        elif not self.experiment:
            self._painter.line(surface, "the opponent is thinking" if self.thinking() else "",
                               [("Esc", "pause, and the keys")])
        return surface


class _Texts:
    """Draws the menus: a card of rows on a plain ground, or a panel over a dimmed frame."""

    def __init__(self) -> None:
        self._fonts, self._patches = Fonts(), Patches()

    def _pen(self, surface: pygame.Surface) -> Pen:
        return Pen(surface, self._patches, self._fonts)

    def _keys(self, pen: Pen, keys: list[tuple[str, str]], y: int, size: int = 17,
              before: str = "") -> None:
        """A line of keys, centred: each key's name in a box, then what it does. ``before``
        are words that come first."""
        gap, pad, high = round(size * 1.5), round(size * 0.5), round(size * 1.6)
        widths = [(pen.width(key, size, True) + 2 * pad, pen.width(does, size))
                  for key, does in keys]
        first = pen.width(before, size) + gap if before else 0
        x = (pen.surface.get_width() - first - sum(key + pad + does for key, does in widths)
             - gap * (len(keys) - 1)) // 2
        if before:
            pen.write(before, (x, y), size, TEXT, anchor="left")
            x += first
        for (key, does), (key_width, does_width) in zip(keys, widths):
            box = pygame.Rect(x, y - high // 2, key_width, high)
            pen.draw(rect(PANEL_EDGE, tuple(box), size * 0.4),
                     rect(PANEL, tuple(box.inflate(-2, -2)), size * 0.4 - 1))
            pen.write(key, box.center, size, TEXT, bold=True)
            pen.write(does, (box.right + pad, y), size, DIM, anchor="left")
            x = box.right + pad + does_width + gap

    def menu(self, menu: StartMenu, message: str) -> pygame.Surface:
        """The start menu: a card with a row a line, the one the menu is on standing out,
        and the button that starts."""
        surface = pygame.Surface(FRAME_SIZE)
        surface.fill(BACKGROUND)
        pen = self._pen(surface)
        width, height = FRAME_SIZE
        pen.write("boardgames-play", (width // 2, 62), 38, TEXT, bold=True)
        rows: list[Row] = menu.rows()
        settings = [row for row in rows if row.key != "start"]
        step = min(46, (height - 318) // max(len(settings), 1))
        card = pygame.Rect(width // 2 - 350, 112, 700, step * len(settings) + 24)
        pen.draw(rect(PANEL_EDGE, tuple(card), 18), rect(PANEL, tuple(card.inflate(-2, -2)), 17))
        for place, row in enumerate(settings):
            on_it = rows.index(row) == menu.position
            y = card.top + 12 + step * place + step // 2
            if on_it:
                pen.draw(rect(ROW_ON, (card.left + 10, y - step // 2 + 3, card.width - 20,
                                       step - 6), 10),
                         rect(CHOSEN, (card.left + 10, y - step // 2 + 10, 5, step - 20), 2))
            # A rule of the game is set a little in, under the game it is a rule of.
            of_the_game = row.key.startswith("rule:")
            pen.write(row.label, (card.left + (58 if of_the_game else 34), y), 23,
                      TEXT if on_it or not of_the_game else DIM, anchor="left")
            shown = f"\u2039  {row.shown}  \u203a" if on_it and len(row.values) > 1 else row.shown
            pen.write(shown, (card.right - 34, y), 23, CHOSEN if on_it else TEXT, bold=on_it,
                      anchor="right")
        button = pygame.Rect(0, 0, 230, 52)
        button.center = (width // 2, card.bottom + 50)
        starting = rows[menu.position].key == "start"
        pen.draw(rect(CHOSEN if starting else PANEL_EDGE, tuple(button), 26),
                 rect(CHOSEN if starting else PANEL, tuple(button.inflate(-4, -4)), 24))
        pen.write("Start", button.center, 26, INK if starting else TEXT, bold=True)
        problem = message or menu.problem
        if problem:
            for place, words in enumerate(_wrapped(problem, 88)[:3]):
                pen.write(words, (width // 2, button.bottom + 30 + 24 * place), 18, REFUSED)
        self._keys(pen, [("up / down", "choose"), ("left / right", "change"),
                         ("select", "start"), ("Esc", "quit")], height - 34)
        return surface

    def line(self, surface: pygame.Surface, words: str, keys: list[tuple[str, str]]) -> None:
        """A line of words and keys above the board, which hides nothing of it."""
        self._keys(self._pen(surface), keys, 16, 14, words)

    def panel(self, surface: pygame.Surface, title: str, rows: list[str], at: int,
              keys: list[list[tuple[str, str]]]) -> None:
        """A panel over the frame, which is dimmed: a title, rows to choose among, lines of
        keys."""
        width, height = surface.get_size()
        dim = pygame.Surface((width, height), pygame.SRCALPHA)
        dim.fill((0, 0, 0, 150))
        surface.blit(dim, (0, 0))
        pen = self._pen(surface)
        box = pygame.Rect(0, 0, 640, 100 + 48 * len(rows) + 34 * len(keys) + 22)
        box.center = (width // 2, height // 2)
        pen.draw(rect(PANEL_EDGE, tuple(box), 20), rect(PANEL, tuple(box.inflate(-2, -2)), 19))
        y = box.top + 48
        if title:
            pen.write(title, (box.centerx, y), 30, TEXT, bold=True)
            y += 58
        for place, row in enumerate(rows):
            if place == at:
                pen.draw(rect(ROW_ON, (box.left + 70, y - 21, box.width - 140, 42), 10),
                         rect(CHOSEN, (box.left + 70, y - 13, 5, 26), 2))
            pen.write(row, (box.centerx, y), 24, TEXT, bold=place == at)
            y += 48
        for place, keys_of_line in enumerate(keys):
            self._keys(pen, keys_of_line, box.bottom - 34 * (len(keys) - place) - 2, 15)


def _wrapped(words: str, width: int) -> list[str]:
    """``words`` on lines of ``width`` characters at most."""
    lines, line = [], ""
    for word in words.split():
        if line and len(line) + 1 + len(word) > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return [*lines, line]


# ---- the window --------------------------------------------------------------------------

_MENU_KEYS = {pygame.K_UP: "up", pygame.K_w: "up", pygame.K_DOWN: "down", pygame.K_s: "down",
              pygame.K_LEFT: "left", pygame.K_a: "left", pygame.K_RIGHT: "right",
              pygame.K_d: "right", pygame.K_SPACE: "select", pygame.K_RETURN: "select",
              pygame.K_KP_ENTER: "select", pygame.K_ESCAPE: "back", pygame.K_n: "next",
              pygame.K_p: "previous", pygame.K_r: "again"}
_MENU_PAD = {pygame.CONTROLLER_BUTTON_DPAD_UP: "up", pygame.CONTROLLER_BUTTON_DPAD_DOWN: "down",
             pygame.CONTROLLER_BUTTON_DPAD_LEFT: "left",
             pygame.CONTROLLER_BUTTON_DPAD_RIGHT: "right", pygame.CONTROLLER_BUTTON_A: "select",
             pygame.CONTROLLER_BUTTON_B: "back", pygame.CONTROLLER_BUTTON_START: "back"}


class Window:
    """The window: it shows what the app says, and gives it the keys and the buttons held."""

    def __init__(self, app: App, fullscreen: bool = False, ticks: int | None = None) -> None:
        pygame.display.init()
        sdl_controller.init()
        self.app, self._ticks = app, ticks
        self._fullscreen = fullscreen
        self._controller = (sdl_controller.Controller(0) if sdl_controller.get_count() else None)
        self._pressed: set[int] = set()
        self._pad_pressed: set[int] = set()
        self._stick = ""
        self._open()

    def _open(self) -> None:
        flags = pygame.FULLSCREEN if self._fullscreen else pygame.RESIZABLE
        size = (0, 0) if self._fullscreen else FRAME_SIZE
        self._screen = pygame.display.set_mode(size, flags)
        pygame.mouse.set_visible(not self._fullscreen)

    def loop(self) -> None:
        """Show the app and step it, ``fps`` times a second, until it is done."""
        app = self.app
        due = time.perf_counter()
        while not app.done and (self._ticks is None or self._ticks > 0):
            self._pressed.clear()
            self._pad_pressed.clear()
            for event in pygame.event.get():
                self._take(event)
            if app.screen == "playing":
                app.tick(self._held())
            if self._ticks is not None:
                self._ticks -= 1
            self._show()
            due = _wait_for(due + 1 / app.fps)

    def _take(self, event: pygame.event.Event) -> None:
        app = self.app
        if event.type == pygame.QUIT:
            app.done = True
        elif event.type == pygame.KEYDOWN:
            self._pressed.add(event.key)
            if event.key == pygame.K_F11:
                self._fullscreen = not self._fullscreen
                self._open()
            elif event.key in _MENU_KEYS:
                self._menu_key(_MENU_KEYS[event.key])
        elif event.type == pygame.CONTROLLERBUTTONDOWN:
            self._pad_pressed.add(event.button)
            if event.button in _MENU_PAD:
                key = _MENU_PAD[event.button]
                if app.screen == "playing" and event.button != pygame.CONTROLLER_BUTTON_START:
                    return      # while playing, only Start is a key of the menus
                self._menu_key(key)
        elif event.type == pygame.CONTROLLERAXISMOTION and app.screen != "playing":
            self._stick_as_keys()
        elif event.type in (pygame.CONTROLLERDEVICEADDED, pygame.CONTROLLERDEVICEREMOVED):
            self._controller = (sdl_controller.Controller(0) if sdl_controller.get_count()
                                else None)

    def _menu_key(self, key: str) -> None:
        """Give the app a key of the menus; while a game is played only Esc and the keys
        that go from a problem to another are."""
        app = self.app
        if app.screen == "playing" and key not in ("back", "next", "previous", "again"):
            return
        before = app.screen
        app.press(key)
        if before == "menu" and app.screen == "playing":
            if not app.experiment:
                save(app.menu.chosen())
            if app.setup.fullscreen != self._fullscreen:
                self._fullscreen = app.setup.fullscreen
                self._open()

    def _stick_as_keys(self) -> None:
        """In a menu the stick is the cursor keys: once each time it is pushed."""
        x = self._controller.get_axis(pygame.CONTROLLER_AXIS_LEFTX) / _AXIS_MAXIMUM
        y = self._controller.get_axis(pygame.CONTROLLER_AXIS_LEFTY) / _AXIS_MAXIMUM
        pushed = ("left" if x < -0.6 else "right" if x > 0.6 else "up" if y < -0.6
                  else "down" if y > 0.6 else "")
        if pushed and pushed != self._stick:
            self._menu_key(pushed)
        if pushed or max(abs(x), abs(y)) < 0.3:
            self._stick = pushed

    def _held(self) -> np.ndarray:
        """The twelve buttons, each held now or pressed since the last tick."""
        keys = pygame.key.get_pressed()
        held = np.zeros(BUTTON_COUNT, np.int8)
        for button, bound in KEYS.items():
            held[button] = any(keys[key] or key in self._pressed for key in bound)
        pad = self._controller
        if pad is not None:
            def down(pad_button: int) -> bool:
                return bool(pad.get_button(pad_button)) or pad_button in self._pad_pressed
            for button, bound in PAD_BUTTONS.items():
                held[button] |= any(down(pad_button) for pad_button in bound)
            x = pad.get_axis(pygame.CONTROLLER_AXIS_LEFTX) / _AXIS_MAXIMUM
            y = pad.get_axis(pygame.CONTROLLER_AXIS_LEFTY) / _AXIS_MAXIMUM
            held[LEFT] |= x < -STICK_HELD
            held[RIGHT] |= x > STICK_HELD
            held[UP] |= y < -STICK_HELD
            held[DOWN] |= y > STICK_HELD
            # A B X Y are the options while options are on the screen, select and back else.
            options = self.app.env.unwrapped.contents().options
            asked = self.app.env.unwrapped.sample()["format"] in ("choice", "judge")
            if (options or asked) and not self.app.env.unwrapped.sample()["asking"]:
                for option, face in zip(OPTIONS, _FACE):
                    held[option] |= down(face)
            else:
                held[SELECT] |= down(_FACE[0])
                held[BACK] |= down(_FACE[1])
        return held

    def _show(self) -> None:
        picture = self.app.picture()
        width, height = self._screen.get_size()
        scale = min(width / picture.get_width(), height / picture.get_height())
        size = (round(picture.get_width() * scale), round(picture.get_height() * scale))
        self._screen.fill((0, 0, 0))
        shown = picture if size == picture.get_size() else pygame.transform.smoothscale(
            picture, size)
        self._screen.blit(shown, ((width - size[0]) // 2, (height - size[1]) // 2))
        pygame.display.flip()
        pygame.display.set_caption(self.app.title())


def _wait_for(moment: float) -> float:
    """Wait until ``moment`` on ``time.perf_counter``'s clock, sleeping most of the way and
    spinning the last 2 ms; return when the round that follows starts, which is now if the
    loop has fallen behind."""
    delay = moment - time.perf_counter()
    if delay < -_GIVE_UP_SECONDS:
        return time.perf_counter()
    if delay > 0.002:
        time.sleep(delay - 0.002)
    while time.perf_counter() < moment:
        pass
    return moment


# ---- the command line --------------------------------------------------------------------


def listing() -> str:
    """The games, their packs, and the opponents, as lines to print."""
    lines, own = [], {}
    for env_id, (name, rules) in envs().items():
        game = make_game(name, **rules)
        packs = ", ".join(packs_for(game)) or "none"
        lines.append(f"{env_id:18} {name:10} packs: {packs}")
        if game.bots:
            own[name] = sorted(game.bots)
    lines.append("opponents: " + ", ".join(sorted(GENERIC_BOTS)) + " (alphabeta?depth=N, "
                 "mcts?playouts=N)")
    lines += [f"  of {name}: {', '.join(bots)}" for name, bots in sorted(own.items())]
    return "\n".join(lines)


def _rule(text: str) -> tuple[str, Any]:
    """A ``--rule`` argument, ``name=value``, the value read as JSON when it is some."""
    name, equals, value = text.partition("=")
    if not name.isidentifier() or not equals:
        raise argparse.ArgumentTypeError(f"{text!r} is not name=value")
    try:
        return name, json.loads(value)
    except ValueError:
        return name, value


def setup_from(options: argparse.Namespace) -> Setup | None:
    """What the flags ask to be played; None when they name no game."""
    if options.game is None:
        return None
    arguments: dict[str, Any] = dict(options.rule or [])
    for name in ("opponent", "side", "problems", "order", "feedback", "on_wrong",
                 "response_seconds", "preview_seconds", "feedback_seconds", "reply_seconds",
                 "attempt_seconds"):
        if getattr(options, name) is not None:
            arguments[name] = getattr(options, name)
    if isinstance(arguments.get("side"), str) and arguments["side"].isdecimal():
        arguments["side"] = int(arguments["side"])
    if "opponent" in arguments:
        arguments |= against(options.game, arguments.pop("opponent"))
    if options.fixation_seconds:
        seconds = options.fixation_seconds
        arguments["fixation_seconds"] = seconds[0] if len(seconds) == 1 else list(seconds[:2])
    if options.show_targets:
        arguments["show_targets"] = True
    return Setup(options.game, arguments, options.on_fail, options.seed, options.fullscreen)


def parser() -> argparse.ArgumentParser:
    made = argparse.ArgumentParser(
        prog="boardgames-play",
        description="Play a board game in a window, against a bot or through a pack of "
                    "problems. With no --game, the start menu.")
    made.add_argument("--game", metavar="ENV_ID", help="the env to play, as --list gives them")
    made.add_argument("--rule", action="append", type=_rule, metavar="NAME=VALUE",
                      help="a rule of the game, over the env id's own (again for another)")
    made.add_argument("--opponent", metavar="SPEC",
                      help="the bot to play against; 'staircase' for the game's own "
                           "staircase of bots, a step up after a game won and a step down "
                           "after a game lost")
    made.add_argument("--side", help="the player's side: its name, its number, or random")
    made.add_argument("--problems", metavar="PACK",
                      help="play the problems of this pack: a pack of the game's, or a file")
    made.add_argument("--order", choices=("sequence", "shuffle"))
    made.add_argument("--on-fail", choices=("next", "retry"), default="next",
                      help="after a failed attempt: the next problem, or the same again")
    made.add_argument("--on-wrong", choices=("fail", "retry"))
    made.add_argument("--feedback", choices=("outcome", "solution", "none"))
    made.add_argument("--response-seconds", type=float, metavar="S")
    made.add_argument("--fixation-seconds", type=float, nargs="+", metavar="S",
                      help="one length, or the two ends of a range")
    made.add_argument("--preview-seconds", type=float, metavar="S")
    made.add_argument("--feedback-seconds", type=float, metavar="S")
    made.add_argument("--attempt-seconds", type=float, metavar="S",
                      help="an attempt at a problem lasts this long after its fixation, "
                           "whenever it is answered")
    made.add_argument("--reply-seconds", type=float, metavar="S")
    made.add_argument("--show-targets", action="store_true",
                      help="mark hints on the board: where a picked piece can go, and the "
                           "points where nothing may be put")
    made.add_argument("--seed", type=int, default=0, help="the first episode's seed")
    made.add_argument("--fullscreen", action="store_true")
    made.add_argument("--experiment", action="store_true",
                      help="the flags alone: no menu, no settings kept, and the window "
                           "closes when the problems are through")
    made.add_argument("--results", metavar="FILE",
                      help="write each attempt's outcome there as JSON")
    made.add_argument("--list", action="store_true",
                      help="list the games, their packs and the opponents, and stop")
    made.add_argument("--ticks", type=int, metavar="N", help=argparse.SUPPRESS)
    return made


def main(arguments: list[str] | None = None) -> None:
    options = parser().parse_args(arguments)
    if options.list:
        print(listing())
        return
    if options.experiment and options.game is None:
        parser().error("--experiment plays what the flags say: it needs --game")
    try:
        setup = setup_from(options)
        app = App(setup, options.experiment, None if options.experiment else load())
    except (ValueError, RuntimeError, gymnasium.error.Error) as error:
        sys.exit(f"boardgames-play: {error}")
    window = Window(app, options.fullscreen, options.ticks)
    try:
        window.loop()
    finally:
        if options.results:
            with open(options.results, "w", encoding="utf-8") as file:
                json.dump({"setup": app.setup.title() if app.setup else "",
                           "attempts": app.results}, file, indent=2)
        app.leave()
        pygame.quit()


if __name__ == "__main__":
    main()
