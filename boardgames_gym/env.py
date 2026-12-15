"""``BoardEnv``: any registered game, played with twelve buttons, tick by tick: whole games
against a bot, or attempts at problems, one an episode.

One env class serves every game. It steps at a fixed rate (``fps`` ticks a second) and reads
no clock: a second is ``fps`` ticks, whatever the time on the wall. An action is the twelve
buttons of :mod:`boardgames_gym.core.buttons`, each held or not during the tick; the env
turns them into presses and the presses into picks, a cursor and moves
(:mod:`boardgames_gym.core.picks`). The same arguments, seed and actions give the same
episode, in another process too.

An episode goes through phases, each lasting a whole number of ticks:

``fixation``
    A cross, if asked for (``fixation_seconds``).
``preview``
    A problem's position, before anything can be answered (``preview_seconds``).
``response``
    The participant's turn: the only phase that takes input. With a time limit
    (``response_seconds``, or a problem's own), a problem not answered in time is failed.
``reply``
    A move that is not the participant's waits here, then is played: the bot's, a move the
    rules force, a move of a problem's script (``reply_seconds``).
``feedback``
    The result stays on the screen (``feedback_seconds``).
``rest``
    The cross again, for what is left of an attempt's time when it has one
    (``attempt_seconds``): an attempt then lasts as long whenever its answer comes.
``done``
    The tick the episode is terminated on.
"""

from __future__ import annotations

import dataclasses
import importlib.metadata
import inspect
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import gymnasium
import numpy as np

from .bots.registry import DEFAULT_BOT, BotDescription, make, resolve
from .bots.worker import Worker
from .core.buttons import (BACK, BUTTON_COUNT, BUTTONS, DIRECTIONS, NEXT, OPTIONS, SELECT,
                           Buttons)
from .core.picks import PickTree, Selection, by_option, middle, pick_tree, reading_order
from .core.rng import Draws, mix
from .game import CHANCE, Game, as_piece, changed_cells, grid_shape, make_game
from .problems.files import CHECKED_WHOLE, find
from .problems.model import Pack, Problem, check, mover_of
from .problems.order import ORDERS, index_at
from .render.layout import FRAME_SIZE, Layout, make_layout
from .render.scene import Option, Scene

#: The phases of an episode, in the order of their numbers in an observation.
PHASES = ("fixation", "preview", "response", "reply", "feedback", "rest", "done")
#: What an episode ends as, for the participant: a game, then an attempt at a problem.
OUTCOMES = ("won", "lost", "draw", "passed", "failed")
#: What the feedback phase shows of an attempt: whether it was right, the right answer too,
#: or nothing.
FEEDBACKS = ("outcome", "solution", "none")
#: What follows a wrong move or a wrong target: the attempt is failed, or goes on.
ON_WRONG = ("fail", "retry")
#: The fields of :meth:`BoardEnv.sample`, in order.
SAMPLE_FIELDS = ("tick", "phase", "position", "to_move", "side", "ply", "cursor", "picked",
                 "focus", "asking", "move", "move_by", "events", "early_presses", "rt_ticks",
                 "outcome", "reason", "problem", "format", "step", "chosen", "opponent",
                 "level", "games", "notes")
#: What a draw is for, mixed with an episode's root to seed it.
_FOR_SIDE, _FOR_FIXATION, _FOR_CHANCE, _FOR_BOT = 1, 2, 3, 4
#: The savestate's layout: a state of another number is refused.
_STATE_SCHEMA = 4
#: The word the feedback phase shows for the reason an attempt ended.
_FEEDBACK_WORDS = {"solved": "correct", "timeout": "too late"}


def _as_notes(source: Any) -> str:
    """What a bot notes of the move it chose (``source`` gives it, as plain data), as JSON;
    "" for a bot that notes nothing."""
    noted = None if source is None else source()
    return "" if noted is None else json.dumps(noted, sort_keys=True, separators=(",", ":"))


@dataclass
class _Episode:
    """Everything of an episode that changes, and nothing else: what a savestate holds.

    :ivar root: the number every draw of the episode follows from.
    :ivar side: the participant's player.
    :ivar start: the position the episode started from, as text.
    :ivar moves: the moves played, drawn and forced ones included.
    :ivar movers: who played each: ``participant``, ``bot``, ``script``, ``chance`` or
        ``forced``.
    :ivar phase_tick: ticks spent in the phase.
    :ivar opened_at: the tick the response window opened on.
    :ivar limit_ticks: ticks a response window stays open for at most; 0 for no limit.
    :ivar reply: the move that waits to be played, who plays it and the tick it is played on.
    :ivar last_cells: the cells of the move played last.
    :ivar last_said: who played the last move and what it was, when it was not the
        participant's and left no mark on the board (``white: pass``).
    :ivar move: the moves played on the latest tick, a space between them.
    :ivar problem: the place in the pack of the problem attempted; -1 in a game.
    :ivar place: where the episode is in the order of the pack's problems; -1 in a game.
    :ivar step: how many moves of the problem's setup and line are played.
    :ivar chosen: the answer given on the latest tick: a move, an option's move, yes or no,
        a target.
    :ivar level: the step of the staircase that the game is played at; -1 without a
        staircase.
    :ivar results: the games that are over, when an episode holds several: each as its
        level, its outcome, its reason, how many moves it had and what the bot noted last.
        ``start`` and ``moves`` are of the game that is played now.
    :ivar memory: what a bot that learns keeps of the games that are over: plain data of
        its own, which it is handed back with each move it is asked for.
    :ivar learning: whether the bot's process is asked for the memory after the game that
        has just ended, and its answer is not taken yet.
    :ivar notes: what the bot noted of the move it played last in the game, as JSON; ""
        when it notes nothing.
    :ivar reply_notes: the notes of the move that waits to be played.
    """

    root: int
    side: int
    start: str
    cursor: str
    fixation_ticks: int = 0
    moves: list[str] = field(default_factory=list)
    movers: list[str] = field(default_factory=list)
    tick: int = 0
    phase: str = "fixation"
    phase_tick: int = 0
    opened_at: int = 0
    limit_ticks: int = 0
    picked: list[str] = field(default_factory=list)
    focus: str | None = None
    asking: str | None = None
    held: list[bool] = field(default_factory=lambda: [True] * BUTTON_COUNT)
    since: list[int] = field(default_factory=lambda: [-1] * BUTTON_COUNT)
    reply: str | None = None
    reply_by: str = ""
    reply_at: int = 0
    last_cells: list[str] = field(default_factory=list)
    last_said: str = ""
    move: str = ""
    move_by: str = ""
    events: list[str] = field(default_factory=list)
    early_presses: int = 0
    rt_ticks: int = -1
    outcome: str = ""
    reason: str = ""
    problem: int = -1
    place: int = -1
    step: int = 0
    previewed: bool = False
    chosen: str = ""
    level: int = -1
    results: list[list[Any]] = field(default_factory=list)
    memory: Any = None
    learning: bool = False
    notes: str = ""
    reply_notes: str = ""


class BoardEnv(gymnasium.Env):
    """A registered game: against a bot, or as attempts at the problems of a pack.

    An action is ``MultiBinary(12)``: the buttons of
    :data:`boardgames_gym.core.buttons.BUTTONS`, each held (1) or not (0) during the tick. A
    button counts when it goes down in the ``response`` phase; a direction or a cycle button
    that stays down counts again after ``repeat_delay_seconds``, then every
    ``repeat_interval_seconds``.

    An observation is a dict: ``board`` (the game's own: by default one plane a piece code,
    holding how many stand on each cell), ``marks`` (four planes over the cells: the cursor,
    the picks, what is pointed at or can be picked now, the last move), ``phase`` (its
    number in :data:`PHASES`), ``to_move`` (the player to move; the number of players when
    nobody is) and ``options`` (which option buttons do something now).

    **A game** (``problems`` is None). An episode is one game against ``opponent``, or
    ``games`` of them, one after another. The reward is 1 on the tick the participant wins a
    game, -1 on the tick they lose one, 0 otherwise. A bot that learns keeps what it learns
    from one game of an episode to the next.

    **A staircase** (``staircase`` lists opponents, the weakest first). An episode is game
    after game. After a game the participant wins, the next one is against the opponent one
    step up; after a game lost, one step down; after a draw, the same one. The level the
    participant plays at is then where they win about as often as they lose. A bot that
    learns hands what it has learnt to the next step when that is the same bot with other
    options; another bot starts from nothing.

    **Problems** (``problems`` names a pack). An episode is one attempt at one problem:
    ``reset(seed=s)`` plays the problem at place ``s`` of the pack's order (``order``; a
    reset without a seed plays the one after the last), and
    ``reset(options={"problem": id_or_place})`` plays the one it names, whatever the seed.
    The participant is the player to move in the problem. The reward is 1 on the tick the
    attempt is passed, 0 otherwise.

    The episode terminates when the ``feedback`` phase of its game, of its last game or of
    its attempt is over; it is never truncated.

    :param game: the registered game's name (``go``). The env ids give it, with the game's
        rules: ``gymnasium.make("CaptureGo-v0")``.
    :param fps: ticks a second. Every argument in seconds is turned into ticks with it.
    :param opponent: in a game, the bot the participant plays against, by its spec; the
        bot that plays at random when nothing names one.
    :param staircase: in place of ``opponent``, the specs of the opponents of a staircase,
        two or more, the weakest first.
    :param staircase_start: the step of the staircase the first game is played at, from 0.
    :param games: how many games an episode holds, each with its own feedback and, when
        ``fixation_seconds`` is set, its own cross first; None for game after game with no
        end, until whoever steps the env stops. A staircase takes more than one.
    :param side: in a game, the participant's player: its number, its name (``black``), or
        ``random`` (drawn from the episode's seed).
    :param problems: a pack of the game's own by its name, a pack file by its path, or the
        problems themselves as a list of tables; None for games.
    :param order: how the pack's problems follow each other: ``sequence`` or ``shuffle``.
    :param fixation_seconds: how long the cross stays before anything else; a number, or a
        ``[low, high]`` range a length is drawn from, a tick as likely as another.
    :param preview_seconds: how long a problem's position is shown before it can be answered.
    :param response_seconds: how long a problem may take to answer, each time the
        participant is asked; None for as long as it takes. A problem's own ``time_limit``
        comes first.
    :param reply_seconds: how long a move that is not the participant's waits before it is
        played; at least one tick.
    :param feedback_seconds: how long the result stays on the screen before the episode ends.
    :param attempt_seconds: how long an attempt at a problem lasts from the end of its
        fixation, whenever it is answered: the cross is shown for what is left once the
        feedback is over. It has to hold the longest course a problem of the pack can
        take: its preview, the script's moves, the time to answer each time the participant
        is asked, the feedback. None for an attempt that ends with its feedback.
    :param feedback: what an attempt's feedback shows: one of :data:`FEEDBACKS`.
    :param on_wrong: what follows a wrong move or a wrong target: one of :data:`ON_WRONG`.
    :param yes_option: the option button that says yes to a ``judge`` problem, 1 or 2; the
        other one says no.
    :param show_targets: whether hints are marked on the board: the cells a picked piece can
        go to, and, where most empty cells can be picked, the ones that cannot.
    :param show_last_move: whether the move played last is marked.
    :param option_labels: what the four option buttons are called on the participant's device.
    :param render_mode: None, or ``"rgb_array"`` for frames.
    :param render_size: a frame's width and height, in pixels.
    :param rules: every other argument is a rule of the game, which the game checks.
    :raises ValueError: an argument is out of range, the game refuses its rules, or the pack
        is not one of this game's with these rules.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 60}

    def __init__(self, game: str, *, fps: float = 60, opponent: str | None = None,
                 staircase: Sequence[str] | None = None, staircase_start: int = 0,
                 games: int | None = 1, side: int | str = 0,
                 problems: str | Path | Sequence[Mapping[str, Any]] | None = None,
                 order: str = "sequence", fixation_seconds: float | Sequence[float] = 0.0,
                 preview_seconds: float = 0.0, response_seconds: float | None = None,
                 reply_seconds: float = 0.8, feedback_seconds: float = 1.0,
                 attempt_seconds: float | None = None,
                 feedback: str = "outcome", on_wrong: str = "fail", yes_option: int = 1,
                 repeat_delay_seconds: float = 0.4, repeat_interval_seconds: float = 0.12,
                 show_targets: bool = False, show_last_move: bool = True,
                 option_labels: Sequence[str] = ("1", "2", "3", "4"),
                 render_mode: str | None = None,
                 render_size: Sequence[int] = FRAME_SIZE, **rules: Any) -> None:
        if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not fps > 0:
            raise ValueError(f"fps {fps!r}: a positive number of ticks a second")
        if render_mode not in (None, "rgb_array"):
            raise ValueError(f"render_mode {render_mode!r}: None or 'rgb_array'")
        self.render_mode = render_mode
        self.metadata = {**self.metadata, "render_fps": fps}
        self._fps = fps
        self._game: Game = make_game(game, **rules)
        hidden = sorted((set(inspect.signature(type(self._game).__init__).parameters)
                         & set(inspect.signature(BoardEnv.__init__).parameters)) - {"self"})
        if hidden:
            raise ValueError(f"{game}: its rules {hidden} have the names of arguments of the "
                             f"env, which takes them for itself; the game has to rename them")
        self._board = self._game.board()
        self._check_the_game()
        self._side = self._side_named(side)
        self._steps = self._staircase(staircase, staircase_start, games, opponent, problems)
        self._first_level, self._games = staircase_start, games
        self._opponent = (self._steps[staircase_start] if self._steps
                          else resolve(DEFAULT_BOT if opponent is None else opponent, self._game))
        self._bot = make(self._opponent, self._game)
        self._pack: Pack | None = None if problems is None else find(self._game, problems)
        # A bot that searches answers from a process of its own: a tick never waits for it,
        # but the one its move is due on. A staircase with one such bot asks them all there.
        self._worker: Worker | None = None
        bots = [make(step, self._game) for step in self._steps] or [self._bot]
        if self._pack is None and any(getattr(bot, "slow", False) for bot in bots):
            self._worker = Worker(self._game, self._opponent.spec)
        for name, value, allowed in (("order", order, ORDERS), ("feedback", feedback, FEEDBACKS),
                                     ("on_wrong", on_wrong, ON_WRONG),
                                     ("yes_option", yes_option, (1, 2))):
            if isinstance(value, bool) or value not in allowed:
                raise ValueError(f"{name} {value!r}: one of {list(allowed)}")
        self._order, self._feedback, self._on_wrong = order, feedback, on_wrong
        self._yes_option = yes_option
        self._place = -1
        self._fixation_range = self._fixation_ticks(fixation_seconds)
        self._preview_ticks = self._ticks("preview_seconds", preview_seconds)
        self._response_ticks = 0
        if response_seconds is not None:
            self._response_ticks = max(self._ticks("response_seconds", response_seconds), 1)
        self._reply_ticks = max(self._ticks("reply_seconds", reply_seconds), 1)
        self._feedback_ticks = self._ticks("feedback_seconds", feedback_seconds)
        self._attempt_ticks = 0
        if attempt_seconds is not None:
            if self._pack is None:
                raise ValueError("attempt_seconds is for problems: a game lasts as long as "
                                 "it is played")
            self._attempt_ticks = max(self._ticks("attempt_seconds", attempt_seconds), 1)
            self._check_the_attempts_fit()
        self._repeat_delay = self._ticks("repeat_delay_seconds", repeat_delay_seconds)
        self._repeat_interval = self._ticks("repeat_interval_seconds", repeat_interval_seconds)
        self._show_targets, self._show_last_move = bool(show_targets), bool(show_last_move)
        self._option_labels = tuple(option_labels)
        if len(self._option_labels) != 4 or not all(
                isinstance(label, str) and label for label in self._option_labels):
            raise ValueError(f"option_labels {option_labels!r}: four names, one a button")
        self._size = tuple(render_size)
        if len(self._size) != 2 or not all(
                isinstance(length, int) and length >= 64 for length in self._size):
            raise ValueError(f"render_size {render_size!r}: a width and a height in pixels, "
                             f"64 or more each")
        self._layouts: dict[bool, Layout] = {}
        self._painter = None
        self._drawn: tuple[Scene, np.ndarray] | None = None
        # The words of the "sure?" that is asked now, with the state and the move they are of.
        self._asked: tuple[Any, str, str] | None = None
        self.action_space = gymnasium.spaces.MultiBinary(BUTTON_COUNT)
        self.observation_space = gymnasium.spaces.Dict({
            "board": self._game.observation_space(),
            "marks": gymnasium.spaces.Box(0, 1, (4, *grid_shape(self._board)), np.uint8),
            "phase": gymnasium.spaces.Discrete(len(PHASES)),
            "to_move": gymnasium.spaces.Discrete(self._game.players + 1),
            "options": gymnasium.spaces.MultiBinary(4),
        })
        #: the fields :meth:`sample` returns
        self.sample_fields = SAMPLE_FIELDS
        self._episode: _Episode | None = None
        self._state: Any = None
        self._tree: PickTree | None = None
        self._buttons: Buttons | None = None
        self._selection: Selection | None = None

    # ---- Gymnasium's interface ---------------------------------------------------------

    def reset(self, *, seed: int | None = None,
              options: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        """:raises ValueError: ``options`` names a problem the pack does not have, or names
        one in an env that plays games."""
        super().reset(seed=seed)
        root = int(self.np_random.integers(0, 2 ** 62))
        low, high = self._fixation_range
        fixation = low + Draws(mix(root, _FOR_FIXATION)).below(high - low + 1)
        if self._pack is None:
            if options and "problem" in options:
                raise ValueError("options: problem: this env plays games; give it problems")
            side = self._side
            if side is None:
                side = Draws(mix(root, _FOR_SIDE)).below(self._game.players)
            self._state = self._game.initial()
            episode = _Episode(root, side, self._game.encode(self._state),
                               middle(self._layout(side)), fixation_ticks=fixation,
                               level=self._first_level if self._steps else -1)
            self._meet(episode.level)
        else:
            place, index = self._place_and_index(seed, options)
            problem = self._pack.problems[index]
            if len(self._pack.problems) > CHECKED_WHOLE:
                check(self._game, problem)
            self._place = place
            self._state = self._game.decode(problem.position)
            side = self._solver(problem)
            limit = self._response_ticks
            if problem.time_limit is not None:
                limit = max(round(problem.time_limit * self._fps), 1)
            episode = _Episode(root, side, problem.position, middle(self._layout(side)),
                               fixation_ticks=fixation, limit_ticks=limit, problem=index,
                               place=place)
        self._episode = episode
        self._buttons = Buttons(self._repeat_delay, self._repeat_interval, episode.held,
                                episode.since)
        self._selection = Selection(episode.cursor, episode.picked)
        self._tree = None
        if episode.fixation_ticks == 0:
            self._go_on()
        return self._observation(), self._info()

    def step(self, action: Any) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        episode = self._episode
        if episode is None:
            raise ValueError("call reset before step")
        if episode.phase == "done":
            raise ValueError("the episode is over: call reset")
        buttons = np.asarray(action).reshape(-1)
        if buttons.shape != (BUTTON_COUNT,):
            raise ValueError(f"an action is {BUTTON_COUNT} buttons, not {np.shape(action)}")
        episode.tick += 1
        episode.phase_tick += 1
        episode.move, episode.move_by, episode.events = "", "", []
        episode.rt_ticks, episode.chosen = -1, ""
        pressed, episode.early_presses = self._buttons.read(
            buttons, accept=episode.phase == "response")
        reward = 0.0
        if episode.phase == "fixation":
            if episode.phase_tick >= episode.fixation_ticks:
                reward = self._go_on()
        elif episode.phase == "preview":
            if episode.phase_tick >= self._preview_ticks:
                reward = self._go_on()
        elif episode.phase == "response":
            reward = self._obey(pressed)
            if (episode.phase == "response" and episode.limit_ticks
                    and episode.tick - episode.opened_at >= episode.limit_ticks):
                reward = self._finish("failed", "timeout")
        elif episode.phase == "reply":
            if episode.tick >= episode.reply_at:
                move, by, episode.reply = episode.reply, episode.reply_by, None
                if by == "bot":
                    move = self._bots_move() if move is None else move
                    episode.notes = episode.reply_notes
                reward = self._play(move, by)
        elif episode.phase == "rest":
            if episode.tick >= episode.fixation_ticks + self._attempt_ticks:
                self._enter("done")
        elif episode.phase_tick >= self._feedback_ticks:
            self._after_the_feedback()
        self._keep_selection()
        return self._observation(), reward, episode.phase == "done", False, self._info()

    def render(self) -> np.ndarray | None:
        """The frame of the latest ``reset`` or ``step``, ``(height, width, 3)`` RGB bytes,
        read-only; drawn once, however often it is asked for. None without a render mode."""
        if self.render_mode is None:
            gymnasium.logger.warn("render_mode is None: this env draws no frame")
            return None
        scene = self.contents()
        if self._drawn is None or self._drawn[0] != scene:
            if self._painter is None:
                from .render.draw import Painter
                self._painter = Painter()
            self._drawn = (scene, self._painter.frame(scene))
        return self._drawn[1]

    def thinking(self) -> bool:
        """Whether the next ``step`` has to wait: the bot's move is due, or what it learns
        from the game that has just ended, and the process that works it out has not
        answered yet. A window steps only when this is False, and so stays alive while a bot
        searches; the episode is the same either way, since it counts ticks and reads no
        clock."""
        episode = self._episode
        if self._worker is None or episode is None or self._worker.ready():
            return False
        if episode.phase == "reply":
            return episode.reply is None and episode.tick + 1 >= episode.reply_at
        return (episode.phase == "feedback" and episode.learning
                and episode.phase_tick + 1 >= self._feedback_ticks)

    def close(self) -> None:
        self._episode = self._state = self._tree = None
        if self._worker is not None:
            self._worker.close()

    # ---- what the env says of itself ---------------------------------------------------

    @property
    def game(self) -> Game:
        """The game the env plays, with its rules."""
        return self._game

    @property
    def pack(self) -> Pack | None:
        """The pack whose problems the env plays attempts at, or None when it plays games."""
        return self._pack

    def contents(self) -> Scene:
        """What the frame of the latest ``reset`` or ``step`` shows, as data."""
        episode = self._started()
        layout = self._layout(episode.side)
        scene = {"size": layout.size, "style": self._board.style, "unit": layout.unit,
                 "board": layout.board, "centre": layout.centre, "strip": layout.strip,
                 "tile": layout.tile, "spots": layout.spots, "edges": self._board.edges}
        if episode.phase in ("fixation", "rest"):
            return Scene(**scene, overlay="fixation")
        standing = None
        if episode.picked:
            standing = self._game.preview(self._state, tuple(episode.picked))
        if standing is None:
            standing = self._game.pieces(self._state)
        pieces = tuple((spot.id, self._painters[as_piece(standing[spot.id]).code],
                        as_piece(standing[spot.id]).count)
                       for spot in layout.spots if spot.id in standing)
        spots = {spot.id for spot in layout.spots}
        with_cursor = episode.phase == "response" and self._format() in ("game", "play",
                                                                         "locate")
        targets, blocked = self._hints(standing)
        return Scene(
            **scene, pieces=pieces, cursor=episode.cursor if with_cursor else None,
            picked=tuple(pick for pick in episode.picked if pick in spots),
            pointed=tuple(target for target in self._pointed_at() if target in spots),
            targets=tuple(target for target in targets if target in spots), blocked=blocked,
            last_move=tuple(episode.last_cells) if self._show_last_move else (),
            counted=self._counted(), marks=self._marks(), options=self._options(),
            keys=self._keys(), prompt=self._prompt(), banner=self._banner())

    def sample(self) -> dict[str, Any]:
        """The state to log for analysis, after the latest ``reset`` or ``step``: each of
        :attr:`sample_fields`.

        ``position`` is the game's state as text; ``to_move`` the player to move, or -1 when
        nobody is; ``side`` the participant's player; ``ply`` the moves played so far;
        ``cursor``, ``picked`` (a space between the picks), ``focus`` and ``asking`` where
        the participant is in entering a move. ``move`` and ``move_by`` are the moves played
        on this tick and who played each (``participant``, ``bot``, ``script``, ``chance``,
        ``forced``), a space between them; ``events`` what the presses of this tick did, in
        order, a space between them; ``early_presses`` the buttons that went down on this
        tick while the env took no input. On the tick of an answer, ``rt_ticks`` is the
        ticks since the response window opened and ``chosen`` the answer (a move, yes or no,
        a target); else -1 and "". ``outcome`` (one of :data:`OUTCOMES`, or "") and
        ``reason`` say how the episode ended. ``problem`` is the problem attempted, as
        ``PACK/ID``, ``format`` its format (``game`` in a game) and ``step`` how many moves
        of its setup and line are played. ``opponent`` is the spec of the bot the game is
        played against ("" for a problem), and ``notes`` what that bot noted of the move it
        played last, as JSON ("" for a bot that notes nothing). ``level`` is the step of a
        staircase the game is played at (-1 without one), and ``games`` how many games of
        the episode are over; in an episode of several games, ``outcome`` and ``reason``
        are those of the game that has just ended, while its feedback is shown.
        """
        episode = self._started()
        mover = self._game.to_move(self._state)
        problem = self._problem()
        values = (episode.tick, episode.phase, self._game.encode(self._state),
                  -1 if mover is None or mover == CHANCE else mover, episode.side,
                  len(episode.moves), episode.cursor, " ".join(episode.picked),
                  episode.focus or "", episode.asking or "", episode.move, episode.move_by,
                  " ".join(episode.events), episode.early_presses, episode.rt_ticks,
                  episode.outcome, episode.reason,
                  "" if problem is None else f"{self._pack.name}/{problem.id}",
                  self._format(), episode.step, episode.chosen,
                  "" if self._pack is not None else self._opponent.spec, episode.level,
                  len(episode.results), episode.notes)
        return dict(zip(SAMPLE_FIELDS, values, strict=True))

    def provenance(self) -> dict[str, Any]:
        """What an episode depends on besides its seed and its actions: the package's version,
        the game and its rules, the tick rate and every length in ticks, the buttons, the
        opponent or the staircase of them, the pack with its hash and its order, and what an
        episode replays from (``replay``: ``"seed and actions"`` when every opponent is
        deterministic)."""
        pack = self._pack
        opponents = self._steps or (self._opponent,)
        return {
            "boardgames_gym_version": importlib.metadata.version("boardgames-gym"),
            "game": self._game.name, "rules": self._game.describe(), "fps": self._fps,
            "buttons": list(BUTTONS),
            "side": "random" if self._side is None else self._game.player_names[self._side],
            "opponent": None if self._steps else self._record(self._opponent),
            "staircase": None if not self._steps else {
                "opponents": [self._record(step) for step in self._steps],
                "start": self._first_level},
            "games": self._games,
            "replay": ("seed and actions" if all(one.deterministic for one in opponents)
                       else "seed, actions and returned moves"),
            "problems": None if pack is None else {
                "pack": pack.name, "sha256": pack.sha256, "count": len(pack.problems),
                "order": self._order, "header": dict(pack.header)},
            "ticks": {"fixation": list(self._fixation_range), "preview": self._preview_ticks,
                      "response": self._response_ticks, "reply": self._reply_ticks,
                      "feedback": self._feedback_ticks, "attempt": self._attempt_ticks,
                      "repeat_delay": self._repeat_delay,
                      "repeat_interval": self._repeat_interval},
            "feedback": self._feedback, "on_wrong": self._on_wrong,
            "yes_option": self._yes_option,
            "show_targets": self._show_targets, "show_last_move": self._show_last_move,
            "option_labels": list(self._option_labels), "render_size": list(self._size),
        }

    def results(self) -> list[dict[str, Any]]:
        """The games that are over, in order, of an episode that holds several: for each
        the ``level`` of the staircase it was played at (-1 without one), its ``opponent``
        (the spec), its ``outcome`` and its ``reason``, how many ``moves`` it had, and the
        ``notes`` of the bot's last move in it (None for a bot that notes nothing). Empty
        for an episode of one game."""
        return [{"level": level, "outcome": outcome, "reason": reason, "moves": moves,
                 "opponent": (self._steps[level] if level >= 0 else self._opponent).spec,
                 "notes": json.loads(notes) if notes else None}
                for level, outcome, reason, moves, notes in self._started().results]

    def _record(self, opponent: BotDescription) -> dict[str, Any]:
        """An opponent's spec, taken apart; and, for a bot whose moves come from a program
        outside this package, what the bot says of that program (its name, its hash)."""
        record = opponent.record()
        about = getattr(make(opponent, self._game), "about", None)
        if about is not None and self._pack is None:
            record["program"] = about()
        return record

    # ---- for agents: what can be answered, and the buttons that answer it --------------

    def legal_moves(self) -> list[str]:
        """The moves the participant may enter now: the game's legal moves while a move is
        asked for (in a game, or in a ``play`` problem); none otherwise."""
        episode = self._started()
        if episode.phase == "response" and self._format() in ("game", "play"):
            return self._game.legal_moves(self._state)
        return []

    def answers(self) -> list[str]:
        """What the participant may answer now, whatever is asked: the legal moves; the
        candidates' moves of a ``choice`` problem; ``yes`` and ``no``; the cells and tiles a
        ``locate`` problem's cursor can select. None outside the ``response`` phase."""
        episode = self._started()
        if episode.phase != "response":
            return []
        form, problem = self._format(), self._problem()
        if form == "choice":
            return [candidate.move for candidate in problem.candidates]
        if form == "judge":
            return ["yes", "no"]
        if form == "locate":
            return [spot.id for spot in self._layout(episode.side).spots]
        return self._game.legal_moves(self._state)

    def solution(self) -> str:
        """The right answer to what a problem asks now: one of :meth:`answers`.

        :raises ValueError: nothing is asked now, or the env plays a game, which has none.
        """
        episode, problem = self._started(), self._problem()
        if problem is None or episode.phase != "response":
            raise ValueError("no problem asks for an answer now")
        if problem.format == "choice":
            return next(candidate.move for candidate in problem.candidates if candidate.correct)
        if problem.format == "judge":
            return "yes" if problem.answer else "no"
        if problem.format == "locate":
            return problem.target
        return (problem.setup + problem.line)[episode.step]

    def presses(self, answer: str) -> list[int]:
        """The buttons that give ``answer`` from where the selection is now, to press one
        after the other, each let go before the next.

        For a move: ``back`` for each pick already made, then for each pick of the move
        ``next`` until it is reached and ``select``, and ``select`` once more for a move
        that asks "sure?". For a candidate of a ``choice`` problem, or ``yes`` or ``no``:
        its option button. For a ``locate`` problem's cell or tile: the directions of a
        shortest way there, then ``select``. An agent that thinks in answers plays with them
        (:class:`boardgames_gym.wrappers.MoveActions`).

        :raises ValueError: nothing is asked now, or ``answer`` is none of :meth:`answers`.
        """
        episode = self._started()
        if episode.phase != "response":
            raise ValueError(f"nothing is answered in the {episode.phase} phase")
        if answer not in self.answers():
            raise ValueError(f"{answer!r} is not a move in {self._game.encode(self._state)!r}"
                             if self._format() in ("game", "play") else
                             f"{answer!r} is no answer to this problem: {self.answers()[:8]}")
        form = self._format()
        if form == "choice":
            return [OPTIONS[self.answers().index(answer)]]
        if form == "judge":
            says_yes = OPTIONS[self._yes_option - 1]
            return [says_yes if answer == "yes" else OPTIONS[2 - self._yes_option]]
        if form == "locate":
            return [*self._way_to(answer), SELECT]
        trial = Selection(episode.cursor, list(episode.picked), episode.focus, episode.asking)
        layout = self._layout(episode.side)
        buttons: list[int] = []

        def press(button: int) -> None:
            buttons.append(button)
            trial.obey(button, self._tree, self._board, layout, self._game, self._state)

        while trial.asking is not None or trial.picked:
            press(BACK)
        for pick in self._game.pick_paths(self._state, answer)[0]:
            for _ in range(len(self._tree.targets(tuple(trial.picked))) + 1):
                reached = trial.focus or trial.under_cursor(
                    self._tree.targets(tuple(trial.picked)), self._board)
                if reached == pick:
                    break
                press(NEXT)
            press(SELECT)
        if trial.asking is not None:
            press(SELECT)
        return buttons

    def _way_to(self, target: str) -> list[int]:
        """The direction buttons of a shortest way for the cursor from where it is to
        ``target``."""
        neighbours = self._layout(self._episode.side).neighbours
        ways: dict[str, list[int]] = {self._episode.cursor: []}
        edge = [self._episode.cursor]
        while edge and target not in ways:
            reached = []
            for spot in edge:
                for button, direction in DIRECTIONS.items():
                    beyond = neighbours[spot][direction]
                    if beyond is not None and beyond not in ways:
                        ways[beyond] = [*ways[spot], button]
                        reached.append(beyond)
            edge = reached
        return ways[target]

    # ---- savestates --------------------------------------------------------------------

    def get_state(self) -> bytes:
        """The episode as it is now, to hand back to :meth:`set_state`: JSON, with the moves
        played from the start rather than the game's own state, so that what a game
        remembers of its past is rebuilt by playing them again."""
        episode = self._started()
        return json.dumps({"schema": _STATE_SCHEMA, "game": self._game.name,
                           "rules": self._game.describe(),
                           "pack": "" if self._pack is None else self._pack.sha256,
                           "staircase": [step.spec for step in self._steps],
                           **dataclasses.asdict(episode)}, separators=(",", ":")).encode()

    def set_state(self, state: bytes) -> None:
        """Go back to the episode that :meth:`get_state` was taken of, in this env or in
        another made with the same arguments.

        :raises ValueError: ``state`` is not a state of this game with these rules and
            these problems.
        """
        try:
            saved = json.loads(state)
            header = tuple(saved.pop(key) for key in ("schema", "game", "rules", "pack",
                                                      "staircase"))
            if header != (_STATE_SCHEMA, self._game.name, self._game.describe(),
                          "" if self._pack is None else self._pack.sha256,
                          [step.spec for step in self._steps]):
                raise ValueError("it is of another game, of other rules, of other problems, "
                                 "of another staircase or of another version")
            episode = _Episode(**saved)
            if episode.level >= len(self._steps) or (episode.level < 0) == bool(self._steps):
                raise ValueError(f"level {episode.level} is no step of the staircase")
            position = self._game.decode(episode.start)
            for move in episode.moves:
                position = self._game.apply(position, move)
        except (KeyError, TypeError, ValueError, UnicodeDecodeError) as error:
            raise ValueError(f"not a state of this env: {error}") from None
        self._episode, self._state = episode, position
        if episode.place >= 0:
            self._place = episode.place
        self._buttons = Buttons(self._repeat_delay, self._repeat_interval, episode.held,
                                episode.since)
        self._selection = Selection(episode.cursor, episode.picked, episode.focus,
                                    episode.asking)
        self._tree = None
        self._meet(episode.level)
        if episode.phase == "response" and self._format() in ("game", "play"):
            self._tree = self._pick_tree()
        if episode.phase == "reply" and episode.reply is None:
            self._ask_the_bot()
        if episode.learning:
            self._ask_to_learn()

    # ---- an episode's course -----------------------------------------------------------

    def _obey(self, pressed: list[int]) -> float:
        """Do what the presses of a tick ask, in order, until one of them is an answer;
        return the reward."""
        episode, form = self._episode, self._format()
        for button in pressed:
            if form in ("game", "play"):
                happened, move = self._selection.obey(
                    button, self._tree, self._board, self._layout(episode.side), self._game,
                    self._state)
                if happened:
                    episode.events.append(happened)
                if move is not None:
                    episode.rt_ticks = episode.tick - episode.opened_at
                    if form == "game":
                        return self._play(move, "participant")
                    return self._answer_with_a_move(move)
            else:
                answered = self._answer_with_a_button(button, form)
                if answered is not None:
                    return answered
        return 0.0

    def _answer_with_a_move(self, move: str) -> float:
        """Take the participant's move in a ``play`` problem: right, it is played and the
        line goes on; wrong, the attempt is failed, or goes on (``on_wrong``)."""
        episode, problem, game = self._episode, self._problem(), self._game
        script = problem.setup + problem.line
        expected, last = script[episode.step], episode.step == len(script) - 1
        episode.chosen = move
        wins = False
        if problem.any_win and move != expected:
            result = game.result(game.apply(self._state, move))
            wins = result is not None and result.winner == episode.side
        if move == expected:
            return self._play(move, "participant")
        if wins or (last and move in problem.accept):
            self._apply(move, "participant")
            return self._finish("passed", "solved")
        episode.events.append("wrong_move")
        if self._on_wrong == "retry":
            return 0.0
        return self._finish("failed", "wrong_move")

    def _answer_with_a_button(self, button: int, form: str) -> float | None:
        """Take a press in a ``choice``, ``judge`` or ``locate`` problem; return the reward
        when the press ended the attempt, None when the attempt goes on."""
        episode, problem = self._episode, self._problem()
        if form == "locate" and button in DIRECTIONS:
            beyond = self._layout(episode.side).neighbours[
                self._selection.cursor][DIRECTIONS[button]]
            if beyond is not None:
                self._selection.cursor = beyond
                episode.events.append("cursor")
            return None
        right: bool
        if form == "locate" and button == SELECT:
            episode.chosen = self._selection.cursor
            right, reason = episode.chosen == problem.target, "wrong_target"
        elif form == "choice" and button in OPTIONS and OPTIONS.index(button) < len(
                problem.candidates):
            chosen = problem.candidates[OPTIONS.index(button)]
            episode.chosen, right, reason = chosen.move, chosen.correct, "wrong_choice"
        elif form == "judge" and button in OPTIONS[:2]:
            said_yes = OPTIONS.index(button) + 1 == self._yes_option
            episode.chosen, right = "yes" if said_yes else "no", said_yes == problem.answer
            reason = "wrong_answer"
        else:
            if button in OPTIONS or button == SELECT:
                episode.events.append("ignored")
            return None
        episode.rt_ticks = episode.tick - episode.opened_at
        if right:
            return self._finish("passed", "solved")
        episode.events.append(reason)
        if form == "locate" and self._on_wrong == "retry":
            return None
        return self._finish("failed", reason)

    def _play(self, move: str, by: str) -> float:
        """Play ``move``, then go on to whatever comes after it; return the reward."""
        self._apply(move, by)
        if self._episode.problem >= 0:
            self._episode.step += 1
        return self._go_on()

    def _apply(self, move: str, by: str) -> None:
        episode = self._episode
        cells = {cell.id for cell in self._board.cells}
        picked = [pick for pick in self._game.picks(self._state, move) if pick in cells]
        # The cells picked to play it; for a move picked by a zone or a tile, the cells it
        # changed.
        episode.last_cells = picked or list(changed_cells(self._game, self._state, move))
        episode.last_said = ""
        mover = self._game.to_move(self._state)
        if not episode.last_cells and by not in ("participant", "chance") and mover is not None:
            episode.last_said = (f"{self._game.player_names[mover]}: "
                                 f"{self._game.move_label(self._state, move)}")
        self._state = self._game.apply(self._state, move)
        episode.moves.append(move)
        episode.movers.append(by)
        episode.move = f"{episode.move} {move}".strip()
        episode.move_by = f"{episode.move_by} {by}".strip()

    def _go_on(self) -> float:
        """Go to the phase that comes next; return the reward."""
        if self._episode.problem >= 0:
            return self._go_on_with_the_problem()
        return self._go_on_with_the_game()

    def _go_on_with_the_game(self) -> float:
        """Go to the phase the game's state calls for: the end, a move that is drawn (played
        at once), a move that is forced or the bot's (played after the reply's delay), or
        the participant's."""
        episode, game = self._episode, self._game
        while True:
            result = game.result(self._state)
            if result is not None:
                outcome = ("draw" if result.winner is None
                           else "won" if result.winner == episode.side else "lost")
                self._finish(outcome, result.reason)
                return {"won": 1.0, "lost": -1.0, "draw": 0.0}[outcome]
            mover = game.to_move(self._state)
            if mover != CHANCE:
                break
            outcomes = game.chance_outcomes(self._state)
            drawn = Draws(mix(episode.root, _FOR_CHANCE, len(episode.moves))).weighted(
                [weight for _, weight in outcomes])
            self._apply(outcomes[drawn][0], "chance")
        forced = game.forced(self._state)
        if forced is not None:
            self._wait_for(forced, "forced")
        elif mover == episode.side:
            self._open_the_window()
        elif self._worker is None:
            learnt = (episode.memory,) if getattr(self._bot, "learns", False) else ()
            move = self._checked(self._bot.choose(game, self._state, self._bots_seed(), *learnt))
            self._wait_for(move, "bot")
            episode.reply_notes = _as_notes(getattr(self._bot, "notes", None))
        else:
            self._ask_the_bot()
            self._wait_for(None, "bot")
        return 0.0

    def _bots_seed(self) -> int:
        """What the bot draws from for its next move: the episode's root and the move's
        number; and, after the first game of a staircase, the game's number."""
        episode = self._episode
        played = (len(episode.results),) if episode.results else ()
        return mix(episode.root, _FOR_BOT, len(episode.moves), *played)

    def _ask_the_bot(self) -> None:
        """Ask the bot's process for the move that comes next."""
        episode = self._episode
        self._worker.ask(episode.start, episode.moves, self._bots_seed(), self._opponent.spec,
                         episode.memory)

    def _bots_move(self) -> str:
        """The move asked of the bot's process, waited for if it is not there yet; its notes
        are kept for the tick it is played on."""
        move = self._checked(self._worker.answer())
        self._episode.reply_notes = _as_notes(lambda: self._worker.notes)
        return move

    def _ask_to_learn(self) -> None:
        """Let a bot that learns take the game that has just ended into its memory: at once,
        or, when the bot is in a process of its own, by the time the feedback is over."""
        episode = self._episode
        episode.learning = False
        if not getattr(self._bot, "learns", False):
            return
        player = next(player for player in range(self._game.players) if player != episode.side)
        if self._worker is None:
            episode.memory = self._bot.learn(self._game, self._state, episode.memory, player)
        else:
            self._worker.ask_to_learn(episode.start, episode.moves, episode.memory, player,
                                      self._opponent.spec)
            episode.learning = True

    def _learnt(self) -> None:
        """Take the memory asked of the bot's process, waited for if it is not there yet."""
        episode = self._episode
        if episode.learning:
            episode.memory, episode.learning = self._worker.learnt(), False

    def _checked(self, move: str) -> str:
        """:raises RuntimeError: the bot's ``move`` is not legal."""
        if move not in self._game.legal_moves(self._state):
            raise RuntimeError(f"bot {self._opponent.spec!r} answered {move!r}, which is not "
                               f"a move in {self._game.encode(self._state)!r}")
        return move

    def _go_on_with_the_problem(self) -> float:
        """Go to the phase the attempt calls for: the preview, a move of the script (played
        after the reply's delay), the participant's answer, or the end once the line is
        played."""
        episode, problem = self._episode, self._problem()
        if not episode.previewed:
            episode.previewed = True
            if self._preview_ticks:
                self._enter("preview")
                return 0.0
        script = problem.setup + (problem.line if problem.format == "play" else ())
        if episode.step < len(problem.setup):
            self._wait_for(script[episode.step], "script")
        elif problem.format != "play":
            self._open_the_window()
        elif episode.step >= len(script):
            return self._finish("passed", "solved")
        elif mover_of(self._game, self._state, episode.side) == "script":
            self._wait_for(script[episode.step], "script")
        else:
            self._open_the_window()
        return 0.0

    def _open_the_window(self) -> None:
        """Start taking the participant's answer."""
        self._enter("response")
        self._episode.opened_at = self._episode.tick
        if self._format() in ("game", "play"):
            self._tree = self._pick_tree()

    def _wait_for(self, move: str | None, by: str) -> None:
        """Play ``move`` once the reply's delay has passed; None for the move asked of the
        bot's process, which is taken then."""
        episode = self._episode
        episode.reply, episode.reply_by, episode.reply_notes = move, by, ""
        episode.reply_at = episode.tick + self._reply_ticks
        self._enter("reply")

    def _finish(self, outcome: str, reason: str) -> float:
        """End the game or the attempt; return an attempt's reward."""
        episode = self._episode
        episode.outcome, episode.reason = outcome, reason
        if self._pack is None and self._games != 1:
            episode.results.append([episode.level, outcome, reason, len(episode.moves),
                                    episode.notes])
            self._ask_to_learn()
        if self._feedback_ticks:
            self._enter("feedback")
        else:
            self._after_the_feedback()
        return 1.0 if outcome == "passed" else 0.0

    def _after_the_feedback(self) -> None:
        """Go to what follows a result: the next game of the episode, the rest of an
        attempt's time, or the end."""
        episode = self._episode
        self._learnt()
        several = self._pack is None and self._games != 1
        if several and (self._games is None or len(episode.results) < self._games):
            self._next_game()
        else:
            self._enter(self._rest_or_done())

    def _next_game(self) -> None:
        """Start the next game of the episode. On a staircase it is against the opponent one
        step up after a game won, one step down after a game lost, the same one after a
        draw; and what a bot has learnt goes on to the same bot only."""
        episode = self._episode
        if self._steps:
            moved = {"won": 1, "lost": -1}.get(episode.results[-1][1], 0)
            level = min(max(episode.level + moved, 0), len(self._steps) - 1)
            if self._steps[level].id != self._steps[episode.level].id:
                episode.memory = None       # a memory is the plain data of one bot
            episode.level = level
            self._meet(episode.level)
        self._state = self._game.initial()
        episode.start = self._game.encode(self._state)
        episode.moves, episode.movers = [], []
        episode.last_cells, episode.last_said = [], ""
        episode.outcome = episode.reason = episode.notes = ""
        self._selection.cursor = middle(self._layout(episode.side))
        low, high = self._fixation_range
        episode.fixation_ticks = low + Draws(mix(
            episode.root, _FOR_FIXATION, len(episode.results))).below(high - low + 1)
        if episode.fixation_ticks:
            self._enter("fixation")
        else:
            self._enter("reply")            # a phase of no input, left at once
            self._go_on()

    def _meet(self, level: int) -> None:
        """Take the staircase's opponent of ``level`` as the one that plays."""
        if level >= 0 and self._opponent is not self._steps[level]:
            self._opponent = self._steps[level]
            self._bot = make(self._opponent, self._game)

    def _check_the_attempts_fit(self) -> None:
        """:raises ValueError: a problem of the pack can take longer than
            ``attempt_seconds``, or as long as it likes."""
        for problem in self._pack.problems:
            limit = self._response_ticks
            if problem.time_limit is not None:
                limit = max(round(problem.time_limit * self._fps), 1)
            if not limit:
                raise ValueError("attempt_seconds needs a time to answer in: "
                                 "response_seconds, or each problem's own time_limit")
            longest = (self._preview_ticks + problem.scripted * self._reply_ticks
                       + problem.asked * limit + self._feedback_ticks)
            if longest > self._attempt_ticks:
                raise ValueError(
                    f"attempt_seconds {self._attempt_ticks / self._fps:g}: problem "
                    f"{problem.id!r} can take {longest / self._fps:g} s (its preview, "
                    f"{problem.scripted} moves of the script, {problem.asked} answers of "
                    f"{limit / self._fps:g} s and the feedback); give at least that")

    def _rest_or_done(self) -> str:
        """The phase that follows an attempt's feedback: the rest of its time, when it has
        a time and some of it is left."""
        episode = self._episode
        left = episode.fixation_ticks + self._attempt_ticks - episode.tick
        return "rest" if self._attempt_ticks and left > 0 else "done"

    def _enter(self, phase: str) -> None:
        episode = self._episode
        episode.phase, episode.phase_tick = phase, 0
        self._tree = None
        self._selection.picked.clear()
        self._selection.focus = self._selection.asking = None

    def _keep_selection(self) -> None:
        """Copy the selection's cursor, focus and pending move into the episode, which is
        what a savestate holds (the picks are one list, shared)."""
        episode, selection = self._episode, self._selection
        episode.cursor, episode.focus, episode.asking = (selection.cursor, selection.focus,
                                                         selection.asking)

    def _pick_tree(self) -> PickTree:
        layout = self._layout(self._episode.side)
        return pick_tree(self._game, self._state, reading_order(self._board, layout))

    # ---- problems ----------------------------------------------------------------------

    def _problem(self) -> Problem | None:
        """The problem attempted, or None in a game."""
        episode = self._episode
        return None if episode.problem < 0 else self._pack.problems[episode.problem]

    def _format(self) -> str:
        """The format of the problem attempted, or ``game``."""
        problem = self._problem()
        return "game" if problem is None else problem.format

    def _place_and_index(self, seed: int | None,
                         options: dict[str, Any] | None) -> tuple[int, int]:
        """Where the episode is in the order of the pack's problems, and the problem played
        there: the one its options name, else the one at its seed, else the one after the
        last episode's."""
        count = len(self._pack.problems)
        place = self._place + 1 if seed is None else seed
        chosen = (options or {}).get("problem")
        if chosen is None:
            return place, index_at(place, count, self._order)
        index = self._pack.index(chosen)
        # The place of that problem in the run of places the episode would have been in.
        run = max(place, 0) // count
        return next(place for place in range(run * count, (run + 1) * count)
                    if index_at(place, count, self._order) == index), index

    def _solver(self, problem: Problem) -> int:
        """The participant's player in ``problem``: the one to move once its setup is
        played; the first player when nobody is."""
        state = self._game.decode(problem.position)
        for move in problem.setup:
            state = self._game.apply(state, move)
        mover = self._game.to_move(state)
        return 0 if mover is None or mover == CHANCE else mover

    # ---- what a frame and an observation show ------------------------------------------

    def _layout(self, side: int) -> Layout:
        flipped = side in self._board.flip_for
        if flipped not in self._layouts:
            self._layouts[flipped] = make_layout(self._game, self._board, self._size, flipped)
        return self._layouts[flipped]

    def _pickable(self) -> tuple[str, ...]:
        """What can be picked now to enter a move; nothing when no move is being entered."""
        if self._tree is None:
            return ()
        return self._tree.targets(tuple(self._episode.picked))

    def _pointed_at(self) -> tuple[str, ...]:
        """What a problem points at on the board: a ``locate`` problem's target, a ``judge``
        problem's marks."""
        problem = self._problem()
        if problem is None or not self._episode.previewed:
            return ()
        return (problem.target,) if problem.format == "locate" else problem.marks

    def _hints(self, standing: Mapping[str, Any]) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """What is marked of the picks that are open, when that is shown: the targets to
        mark, and the empty cells that cannot be picked.

        An empty cell that can be picked is marked; but where more than half of the empty
        cells can be picked, the ones that cannot are marked instead, since those few are the
        news (a point of a Go board where no stone may be put). A cell with a piece on it is
        marked once something is picked (a piece to take), and not before: a mark on every
        piece that can move says little."""
        pickable = self._pickable() if self._show_targets else ()
        if not pickable:
            return (), ()
        empty = [cell.id for cell in self._board.cells if cell.id not in standing]
        open_cells = set(pickable).intersection(empty)
        most_are_open = 2 * len(open_cells) > len(empty)
        blocked = tuple(cell for cell in empty if cell not in open_cells) if most_are_open else ()
        marked = tuple(target for target in pickable
                       if (target in standing and self._episode.picked)
                       or (target in open_cells and not most_are_open))
        return marked, blocked

    def _marks(self) -> tuple[tuple[str, tuple[str, ...], str], ...]:
        """The moves pointed at: a ``choice`` problem's candidates, each with its button's
        name; and in the feedback, when it shows the solution, the right move alone."""
        episode, problem = self._episode, self._problem()
        if problem is None or episode.phase in ("preview", "reply"):
            return ()
        showing_solution = (self._feedback == "solution"
                            and episode.phase in ("feedback", "done"))
        marks = []
        if problem.format == "choice":
            for label, candidate in zip(self._option_labels, problem.candidates):
                if candidate.correct or not showing_solution:
                    mark = self._game.mark_move(self._state, candidate.move)
                    marks.append((mark.kind, mark.cells, label))
        elif problem.format == "play" and showing_solution and episode.outcome == "failed":
            right = (problem.setup + problem.line)[episode.step]
            mark = self._game.mark_move(self._state, right)
            marks.append((mark.kind, mark.cells, ""))
        return tuple(marks)

    def _options(self) -> tuple[Option, ...]:
        """The option buttons that do something now: "yes" to a move that asks, yes and no
        to a ``judge`` problem, else the choices that can be picked."""
        episode = self._episode
        if episode.phase != "response":
            return ()
        if episode.asking is not None:
            return (Option(self._option_labels[0], "yes"),)
        if self._format() == "judge":
            words = ("yes", "no") if self._yes_option == 1 else ("no", "yes")
            return tuple(Option(label, word) for label, word in zip(self._option_labels, words))
        labels = {choice.id: choice.label for choice in self._board.choices}
        choices = [target for target in self._pickable() if target in labels]
        return tuple(Option(self._option_labels[place], labels[choice], choice == episode.focus)
                     for place, choice in enumerate(choices[:4]))

    def _keys(self) -> tuple[tuple[str, str], ...]:
        """The tiles an option button picks now, each with the name of its button."""
        episode = self._episode
        if (episode.phase != "response" or episode.asking is not None
                or self._format() not in ("game", "play")):
            return ()
        tiles = {tile.id for tile in self._board.tiles}
        return tuple((target, self._option_labels[place])
                     for place, target in enumerate(by_option(self._pickable(), self._board))
                     if target in tiles)

    def _counted(self) -> tuple[tuple[str, str], ...]:
        """The cells the game says count for a side, each with that side's painter."""
        counted = self._game.counted(self._state, self._episode.asking)
        return tuple((cell.id, self._painters[counted[cell.id]])
                     for cell in self._board.cells if cell.id in counted)

    def _question(self) -> str:
        """The words of the "sure?" that is asked now. A game may count to find them, so
        they are worked out once for a state and a move."""
        move = self._episode.asking
        if self._asked is None or self._asked[0] is not self._state or self._asked[1] != move:
            self._asked = (self._state, move, self._game.question(self._state, move))
        return self._asked[2]

    def _prompt(self) -> str:
        problem = self._problem()
        if problem is not None and problem.prompt:
            return problem.prompt
        if problem is not None and problem.format == "judge":
            return problem.question
        if problem is not None and problem.format == "locate":
            return "go to the mark"
        mover = self._game.to_move(self._state)
        if mover is None or mover == CHANCE:
            return ""
        to_move = f"{self._game.player_names[mover]} to move"
        if problem is not None and problem.format == "choice":
            return f"{to_move}: which move?"
        if self._episode.last_said:
            return f"{self._episode.last_said}. {to_move}"
        return to_move

    def _banner(self) -> str:
        episode, names = self._episode, self._game.player_names
        if episode.asking is not None:
            return self._question()
        if episode.phase == "reply" and episode.reply_by == "forced":
            return f"no choice: {self._game.move_label(self._state, episode.reply)}"
        if not episode.outcome:
            return ""
        if episode.outcome in ("passed", "failed"):
            if self._feedback == "none":
                return ""
            word = _FEEDBACK_WORDS.get(episode.reason, "wrong")
            problem = self._problem()
            if self._feedback == "solution" and problem.format == "judge":
                return f"{word}: {'yes' if problem.answer else 'no'}"
            return word
        if episode.outcome == "draw":
            return f"draw: {episode.reason}"
        winner = episode.side if episode.outcome == "won" else next(
            player for player in range(self._game.players) if player != episode.side)
        return f"{names[winner]} wins: {episode.reason}"

    def _observation(self) -> dict[str, Any]:
        episode = self._episode
        cells = [cell.id for cell in self._board.cells]
        marks = np.zeros((4, len(cells)), np.uint8)
        scene = self.contents()
        pointed = [cell for _, marked, _ in scene.marks for cell in marked]
        for plane, marked in enumerate(([scene.cursor] if scene.cursor else [], episode.picked,
                                        [*scene.pointed, *pointed, *self._pickable()],
                                        episode.last_cells)):
            for target in marked:
                if target in cells:
                    marks[plane, cells.index(target)] = 1
        mover = self._game.to_move(self._state)
        options = np.zeros(4, np.int8)
        live = max(len(scene.options), len(scene.keys))
        if episode.phase == "response" and self._format() == "choice":
            live = len(self._problem().candidates)
        options[:live] = 1
        return {
            "board": self._game.observe(self._state),
            "marks": marks.reshape(4, *grid_shape(self._board)),
            "phase": PHASES.index(episode.phase),
            "to_move": self._game.players if mover is None or mover == CHANCE else mover,
            "options": options,
        }

    def _info(self) -> dict[str, Any]:
        return self.sample()

    # ---- checks ------------------------------------------------------------------------

    def _started(self) -> _Episode:
        if self._episode is None:
            raise ValueError("call reset first")
        return self._episode

    def _check_the_game(self) -> None:
        """Refuse a game whose pieces nothing here can draw."""
        from .render.draw import check_painter
        for code, painter in self._game.piece_codes.items():
            try:
                check_painter(painter, self._game.name)
            except ValueError as error:
                raise ValueError(f"{self._game.name}: piece {code!r}: {error}") from None
        # In a scene a sprite names its game, so that a scene alone says what is drawn.
        self._painters = {
            code: painter.replace("sprite:", f"sprite:{self._game.name}/", 1)
            if painter.startswith("sprite:") else painter
            for code, painter in self._game.piece_codes.items()}

    def _staircase(self, staircase: Any, start: Any, games: Any, opponent: str | None,
                   problems: Any) -> tuple[BotDescription, ...]:
        """The opponents of the staircase, each checked; none without a staircase.

        :raises ValueError: the staircase, its start or its games are not what they say, or
            come with what they do not go with.
        """
        if games is not None and (isinstance(games, bool) or not isinstance(games, int)
                                  or games < 1):
            raise ValueError(f"games {games!r}: a whole number of games, 1 or more, or None "
                             f"for game after game with no end")
        if problems is not None and games != 1:
            raise ValueError("games is for games against a bot: an attempt at a problem is "
                             "an episode of its own")
        if staircase is None:
            if start != 0:
                raise ValueError("staircase_start is for a staircase")
            return ()
        if problems is not None or opponent is not None:
            raise ValueError("a staircase is for games, and in place of an opponent")
        if games == 1:
            raise ValueError("a staircase takes more than one game: give games, or None for "
                             "game after game with no end")
        if isinstance(staircase, (str, bytes)) or not isinstance(staircase, Sequence) or len(
                staircase) < 2:
            raise ValueError(f"staircase {staircase!r}: the specs of two opponents or more, "
                             f"the weakest first")
        steps = tuple(resolve(spec, self._game) for spec in staircase)
        if isinstance(start, bool) or not isinstance(start, int) or not 0 <= start < len(steps):
            raise ValueError(f"staircase_start {start!r}: a step of the staircase, from 0 to "
                             f"{len(steps) - 1}")
        return steps

    def _side_named(self, side: int | str) -> int | None:
        """The participant's player, or None when it is drawn each episode."""
        names = self._game.player_names
        if side == "random" and not isinstance(side, bool):
            return None
        if isinstance(side, str) and side in names:
            return names.index(side)
        if isinstance(side, int) and not isinstance(side, bool) and 0 <= side < len(names):
            return side
        raise ValueError(f"side {side!r}: one of {list(names)}, its number from 0, or 'random'")

    def _ticks(self, name: str, seconds: float) -> int:
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or seconds < 0:
            raise ValueError(f"{name} {seconds!r}: a number of seconds, 0 or more")
        return round(seconds * self._fps)

    def _fixation_ticks(self, seconds: float | Sequence[float]) -> tuple[int, int]:
        """The shortest and the longest fixation, in ticks."""
        if isinstance(seconds, (int, float)) and not isinstance(seconds, bool):
            seconds = (seconds, seconds)
        if isinstance(seconds, (str, bytes)) or not isinstance(seconds, Sequence) or len(
                seconds) != 2:
            raise ValueError(f"fixation_seconds {seconds!r}: a number of seconds, or a "
                             f"[low, high] range of them")
        low, high = (self._ticks("fixation_seconds", length) for length in seconds)
        if low > high:
            raise ValueError(f"fixation_seconds {list(seconds)!r}: the low end comes first")
        return low, high
