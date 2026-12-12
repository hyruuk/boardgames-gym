"""``BoardEnv``: any registered game against a bot, played with twelve buttons, tick by tick.

One env class serves every game. It steps at a fixed rate (``fps`` ticks a second) and reads
no clock: a second is ``fps`` ticks, whatever the time on the wall. An action is the twelve
buttons of :mod:`boardgames_gym.core.buttons`, each held or not during the tick; the env
turns them into presses and the presses into picks, a cursor and moves
(:mod:`boardgames_gym.core.picks`). The same seed and the same actions give the same episode,
in another process too.

An episode is one game. It goes through phases, each lasting a whole number of ticks:
``fixation`` (a cross, if asked for), then ``response`` (the participant's move: the only
phase that takes input) and ``reply`` (the bot's move, played ``reply_seconds`` after the
participant's, or a move the rules force) in turn, then ``feedback`` (the result stays on the
screen) and ``done``, the tick the episode is terminated on.
"""

from __future__ import annotations

import dataclasses
import importlib.metadata
import inspect
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import gymnasium
import numpy as np

from .bots.registry import DEFAULT_BOT, make, resolve
from .core.buttons import BACK, BUTTON_COUNT, BUTTONS, NEXT, SELECT, Buttons
from .core.picks import PickTree, Selection, middle, pick_tree, reading_order
from .core.rng import Draws, mix
from .game import CHANCE, Game, as_piece, grid_shape, make_game
from .render.layout import FRAME_SIZE, Layout, make_layout
from .render.scene import Option, Scene

#: The phases of an episode, in the order of their numbers in an observation.
PHASES = ("fixation", "response", "reply", "feedback", "done")
#: What an episode ends as, for the participant.
OUTCOMES = ("won", "lost", "draw")
#: The fields of :meth:`BoardEnv.sample`, in order.
SAMPLE_FIELDS = ("tick", "phase", "position", "to_move", "side", "ply", "cursor", "picked",
                 "focus", "asking", "move", "move_by", "events", "early_presses", "rt_ticks",
                 "outcome", "reason")
#: What a draw is for, mixed with an episode's root to seed it.
_FOR_SIDE, _FOR_FIXATION, _FOR_CHANCE, _FOR_BOT = 1, 2, 3, 4
#: The savestate's layout: a state of another number is refused.
_STATE_SCHEMA = 1


@dataclass
class _Episode:
    """Everything of an episode that changes, and nothing else: what a savestate holds.

    :ivar root: the number every draw of the episode follows from.
    :ivar side: the participant's player.
    :ivar start: the position the game started from, as text.
    :ivar moves: the moves played, drawn and forced ones included.
    :ivar movers: who played each: ``participant``, ``bot``, ``chance`` or ``forced``.
    :ivar phase_tick: ticks spent in the phase.
    :ivar opened_at: the tick the response window opened on.
    :ivar reply: the move that waits to be played, who plays it and the tick it is played on.
    :ivar last_cells: the cells of the move played last.
    :ivar move: the moves played on the latest tick, a space between them.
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
    picked: list[str] = field(default_factory=list)
    focus: str | None = None
    asking: str | None = None
    held: list[bool] = field(default_factory=lambda: [True] * BUTTON_COUNT)
    since: list[int] = field(default_factory=lambda: [-1] * BUTTON_COUNT)
    reply: str | None = None
    reply_by: str = ""
    reply_at: int = 0
    last_cells: list[str] = field(default_factory=list)
    move: str = ""
    move_by: str = ""
    events: list[str] = field(default_factory=list)
    early_presses: int = 0
    rt_ticks: int = -1
    outcome: str = ""
    reason: str = ""


class BoardEnv(gymnasium.Env):
    """A registered game against a bot.

    An action is ``MultiBinary(12)``: the buttons of
    :data:`boardgames_gym.core.buttons.BUTTONS`, each held (1) or not (0) during the tick. A
    button counts when it goes down in the ``response`` phase; a direction or a cycle button
    that stays down counts again after ``repeat_delay_seconds``, then every
    ``repeat_interval_seconds``.

    An observation is a dict: ``board`` (the game's own: by default one plane a piece code,
    holding how many stand on each cell), ``marks`` (four planes over the cells: the cursor,
    the picks, what can be picked now, the last move), ``phase`` (its number in
    :data:`PHASES`), ``to_move`` (the player to move; the number of players when nobody is)
    and ``options`` (which option buttons do something now).

    The reward is 1 on the tick the participant wins, -1 on the tick they lose, 0 otherwise.
    The episode terminates when the ``feedback`` phase is over; it is never truncated.

    :param game: the registered game's name (``kinarow``). The env ids give it, with the
        game's rules: ``gymnasium.make("ConnectFour-v0")``.
    :param fps: ticks a second. Every argument in seconds is turned into ticks with it.
    :param opponent: the bot the participant plays against, by its spec (``random``).
    :param side: the participant's player: its number, its name (``black``), or ``random``
        (drawn from the episode's seed).
    :param fixation_seconds: how long the cross stays before the game; a number, or a
        ``[low, high]`` range a length is drawn from, a tick as likely as another.
    :param reply_seconds: how long after the participant's move the bot's is played; at least
        one tick.
    :param feedback_seconds: how long the result stays on the screen before the episode ends.
    :param show_targets: whether what can be picked now is marked on the board.
    :param show_last_move: whether the move played last is marked.
    :param option_labels: what the four option buttons are called on the participant's device.
    :param render_mode: None, or ``"rgb_array"`` for frames.
    :param render_size: a frame's width and height, in pixels.
    :param rules: every other argument is a rule of the game, which the game checks.
    :raises ValueError: an argument is out of range, or the game refuses its rules.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 60}

    def __init__(self, game: str, *, fps: float = 60, opponent: str = DEFAULT_BOT,
                 side: int | str = 0, fixation_seconds: float | Sequence[float] = 0.0,
                 reply_seconds: float = 0.8, feedback_seconds: float = 1.0,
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
        self._opponent = resolve(opponent, self._game)
        self._bot = make(self._opponent, self._game)
        self._fixation_range = self._fixation_ticks(fixation_seconds)
        self._reply_ticks = max(self._ticks("reply_seconds", reply_seconds), 1)
        self._feedback_ticks = self._ticks("feedback_seconds", feedback_seconds)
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
        super().reset(seed=seed)
        root = int(self.np_random.integers(0, 2 ** 62))
        side = self._side
        if side is None:
            side = Draws(mix(root, _FOR_SIDE)).below(self._game.players)
        low, high = self._fixation_range
        self._state = self._game.initial()
        self._episode = episode = _Episode(
            root, side, self._game.encode(self._state), middle(self._layout(side)),
            fixation_ticks=low + Draws(mix(root, _FOR_FIXATION)).below(high - low + 1))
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
        episode.move, episode.move_by, episode.events, episode.rt_ticks = "", "", [], -1
        pressed, episode.early_presses = self._buttons.read(
            buttons, accept=episode.phase == "response")
        reward = 0.0
        if episode.phase == "fixation":
            if episode.phase_tick >= episode.fixation_ticks:
                reward = self._go_on()
        elif episode.phase == "response":
            reward = self._obey(pressed)
        elif episode.phase == "reply":
            if episode.tick >= episode.reply_at:
                move, by, episode.reply = episode.reply, episode.reply_by, None
                reward = self._play(move, by)
        elif episode.phase_tick >= self._feedback_ticks:
            self._enter("done")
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

    def close(self) -> None:
        self._episode = self._state = self._tree = None

    # ---- what the env says of itself ---------------------------------------------------

    def contents(self) -> Scene:
        """What the frame of the latest ``reset`` or ``step`` shows, as data."""
        episode = self._started()
        layout = self._layout(episode.side)
        scene = {"size": layout.size, "style": self._board.style, "unit": layout.unit,
                 "board": layout.board, "centre": layout.centre, "strip": layout.strip,
                 "tile": layout.tile, "spots": layout.spots, "edges": self._board.edges}
        if episode.phase == "fixation":
            return Scene(**scene, overlay="fixation")
        standing = None
        if episode.picked:
            standing = self._game.preview(self._state, tuple(episode.picked))
        if standing is None:
            standing = self._game.pieces(self._state)
        pieces = tuple((spot.id, self._game.piece_codes[as_piece(standing[spot.id]).code],
                        as_piece(standing[spot.id]).count)
                       for spot in layout.spots if spot.id in standing)
        responding = episode.phase == "response"
        pickable = self._tree.targets(tuple(episode.picked)) if responding else ()
        spots = {spot.id for spot in layout.spots}
        return Scene(
            **scene, pieces=pieces, cursor=episode.cursor if responding else None,
            picked=tuple(pick for pick in episode.picked if pick in spots),
            targets=tuple(target for target in pickable
                          if target in spots) if self._show_targets else (),
            last_move=tuple(episode.last_cells) if self._show_last_move else (),
            options=self._options(pickable), prompt=self._prompt(), banner=self._banner())

    def sample(self) -> dict[str, Any]:
        """The state to log for analysis, after the latest ``reset`` or ``step``: each of
        :attr:`sample_fields`. ``position`` is the game's state as text; ``to_move`` the
        player to move, or -1 when the game is over; ``ply`` the moves played so far;
        ``cursor``, ``picked`` (a space between the picks), ``focus`` and ``asking`` where
        the participant is in entering a move; ``move`` and ``move_by`` the moves played on
        this tick and who played each (``participant``, ``bot``, ``chance``, ``forced``), a
        space between them; ``events`` what the presses of this tick did, in order, a space
        between them; ``early_presses`` the buttons that went down on this tick while the
        env took no input; ``rt_ticks`` on the tick of the participant's move, the ticks
        since the response window opened, else -1; ``outcome`` (``won``, ``lost``, ``draw``
        or "") and ``reason`` how the game ended."""
        episode = self._started()
        mover = self._game.to_move(self._state)
        values = (episode.tick, episode.phase, self._game.encode(self._state),
                  -1 if mover is None else mover, episode.side, len(episode.moves),
                  episode.cursor, " ".join(episode.picked), episode.focus or "",
                  episode.asking or "", episode.move, episode.move_by, " ".join(episode.events),
                  episode.early_presses, episode.rt_ticks, episode.outcome, episode.reason)
        return dict(zip(SAMPLE_FIELDS, values, strict=True))

    def provenance(self) -> dict[str, Any]:
        """What an episode depends on besides its seed and its actions: the package's version,
        the game and its rules, the tick rate and every length in ticks, the buttons, the
        opponent, and what an episode replays from (``replay``: ``"seed and actions"`` when
        the opponent is deterministic)."""
        return {
            "boardgames_gym_version": importlib.metadata.version("boardgames-gym"),
            "game": self._game.name, "rules": self._game.describe(), "fps": self._fps,
            "buttons": list(BUTTONS),
            "side": "random" if self._side is None else self._game.player_names[self._side],
            "opponent": self._opponent.record(),
            "replay": ("seed and actions" if self._opponent.deterministic
                       else "seed, actions and returned moves"),
            "ticks": {"fixation": list(self._fixation_range), "reply": self._reply_ticks,
                      "feedback": self._feedback_ticks, "repeat_delay": self._repeat_delay,
                      "repeat_interval": self._repeat_interval},
            "show_targets": self._show_targets, "show_last_move": self._show_last_move,
            "option_labels": list(self._option_labels), "render_size": list(self._size),
        }

    @property
    def game(self) -> Game:
        """The game the env plays, with its rules."""
        return self._game

    def legal_moves(self) -> list[str]:
        """The moves the participant may play now; none outside the ``response`` phase."""
        episode = self._started()
        return self._game.legal_moves(self._state) if episode.phase == "response" else []

    def presses(self, move: str) -> list[int]:
        """The buttons that play ``move`` from where the selection is now, to press one after
        the other, each let go before the next: ``back`` for each pick already made, then for
        each pick of the move ``next`` until it is reached and ``select``, and ``select``
        once more for a move that asks "sure?". An agent that thinks in moves plays with them
        (:class:`boardgames_gym.wrappers.MoveActions`).

        :raises ValueError: no move is being entered, or ``move`` is not legal now.
        """
        episode = self._started()
        if episode.phase != "response":
            raise ValueError(f"no move is entered in the {episode.phase} phase")
        if move not in self._game.legal_moves(self._state):
            raise ValueError(f"{move!r} is not a move in {self._game.encode(self._state)!r}")
        trial = Selection(episode.cursor, list(episode.picked), episode.focus, episode.asking)
        layout = self._layout(episode.side)
        buttons: list[int] = []

        def press(button: int) -> None:
            buttons.append(button)
            trial.obey(button, self._tree, self._board, layout, self._game, self._state)

        while trial.asking is not None or trial.picked:
            press(BACK)
        for pick in self._game.pick_paths(self._state, move)[0]:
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

    def get_state(self) -> bytes:
        """The episode as it is now, to hand back to :meth:`set_state`: JSON, with the moves
        played from the start rather than the game's own state, so that what a game
        remembers of its past is rebuilt by playing them again."""
        episode = self._started()
        return json.dumps({"schema": _STATE_SCHEMA, "game": self._game.name,
                           "rules": self._game.describe(), **dataclasses.asdict(episode)},
                          separators=(",", ":")).encode()

    def set_state(self, state: bytes) -> None:
        """Go back to the episode that :meth:`get_state` was taken of, in this env or in
        another made with the same arguments.

        :raises ValueError: ``state`` is not a state of this game with these rules.
        """
        try:
            saved = json.loads(state)
            if (saved.pop("schema"), saved.pop("game"), saved.pop("rules")) != (
                    _STATE_SCHEMA, self._game.name, self._game.describe()):
                raise ValueError("it is of another game, of other rules or of another version")
            episode = _Episode(**saved)
            position = self._game.decode(episode.start)
            for move in episode.moves:
                position = self._game.apply(position, move)
        except (KeyError, TypeError, ValueError, UnicodeDecodeError) as error:
            raise ValueError(f"not a state of this env: {error}") from None
        self._episode, self._state = episode, position
        self._buttons = Buttons(self._repeat_delay, self._repeat_interval, episode.held,
                                episode.since)
        self._selection = Selection(episode.cursor, episode.picked, episode.focus,
                                    episode.asking)
        self._tree = None
        if episode.phase == "response":
            self._tree = self._pick_tree()

    # ---- an episode's course -----------------------------------------------------------

    def _obey(self, pressed: list[int]) -> float:
        """Do what the presses of a tick ask, in order, until one of them plays a move."""
        episode = self._episode
        for button in pressed:
            happened, move = self._selection.obey(button, self._tree, self._board,
                                                  self._layout(episode.side), self._game,
                                                  self._state)
            if happened:
                episode.events.append(happened)
            if move is not None:
                episode.rt_ticks = episode.tick - episode.opened_at
                return self._play(move, "participant")
        return 0.0

    def _play(self, move: str, by: str) -> float:
        """Play ``move``, then go on to whatever comes after it; return the reward."""
        self._apply(move, by)
        return self._go_on()

    def _apply(self, move: str, by: str) -> None:
        episode = self._episode
        before = self._game.pieces(self._state)
        cells = {cell.id for cell in self._board.cells}
        picked = [pick for pick in self._game.picks(self._state, move) if pick in cells]
        self._state = self._game.apply(self._state, move)
        after = self._game.pieces(self._state)
        # The cells picked to play it; for a move picked by a zone or a tile, the cells it
        # changed.
        episode.last_cells = picked or [cell.id for cell in self._board.cells
                                        if before.get(cell.id) != after.get(cell.id)]
        episode.moves.append(move)
        episode.movers.append(by)
        episode.move = f"{episode.move} {move}".strip()
        episode.move_by = f"{episode.move_by} {by}".strip()

    def _go_on(self) -> float:
        """Go to the phase the game's state calls for: the end, a move that is drawn (played
        at once), a move that is forced or the bot's (played after the reply's delay), or
        the participant's. Return the reward."""
        episode, game = self._episode, self._game
        while True:
            result = game.result(self._state)
            if result is not None:
                episode.outcome = ("draw" if result.winner is None
                                   else "won" if result.winner == episode.side else "lost")
                episode.reason = result.reason
                self._enter("feedback" if self._feedback_ticks else "done")
                return {"won": 1.0, "lost": -1.0, "draw": 0.0}[episode.outcome]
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
            self._tree = self._pick_tree()
            episode.opened_at = episode.tick
            self._enter("response")
        else:
            move = self._bot.choose(game, self._state,
                                    mix(episode.root, _FOR_BOT, len(episode.moves)))
            if move not in game.legal_moves(self._state):
                raise RuntimeError(f"bot {self._opponent.spec!r} answered {move!r}, which is "
                                   f"not a move in {game.encode(self._state)!r}")
            self._wait_for(move, "bot")
        return 0.0

    def _wait_for(self, move: str, by: str) -> None:
        episode = self._episode
        episode.reply, episode.reply_by = move, by
        episode.reply_at = episode.tick + self._reply_ticks
        self._enter("reply")

    def _enter(self, phase: str) -> None:
        episode = self._episode
        episode.phase, episode.phase_tick = phase, 0
        if phase != "response":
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

    # ---- what a frame and an observation show ------------------------------------------

    def _layout(self, side: int) -> Layout:
        flipped = side in self._board.flip_for
        if flipped not in self._layouts:
            self._layouts[flipped] = make_layout(self._game, self._board, self._size, flipped)
        return self._layouts[flipped]

    def _options(self, pickable: tuple[str, ...]) -> tuple[Option, ...]:
        """The option buttons that do something now: "yes" to a move that asks, else the
        choices that can be picked."""
        episode = self._episode
        if episode.asking is not None:
            return (Option(self._option_labels[0], "yes"),)
        labels = {choice.id: choice.label for choice in self._board.choices}
        choices = [target for target in pickable if target in labels]
        return tuple(Option(self._option_labels[place], labels[choice], choice == episode.focus)
                     for place, choice in enumerate(choices[:4]))

    def _prompt(self) -> str:
        mover = self._game.to_move(self._state)
        if mover is None or mover == CHANCE:
            return ""
        return f"{self._game.player_names[mover]} to move"

    def _banner(self) -> str:
        episode, names = self._episode, self._game.player_names
        if episode.asking is not None:
            return f"{self._game.move_label(self._state, episode.asking)}?"
        if episode.phase == "reply" and episode.reply_by == "forced":
            return f"no choice: {self._game.move_label(self._state, episode.reply)}"
        if not episode.outcome:
            return ""
        if episode.outcome == "draw":
            return f"draw: {episode.reason}"
        winner = episode.side if episode.outcome == "won" else next(
            player for player in range(self._game.players) if player != episode.side)
        return f"{names[winner]} wins: {episode.reason}"

    def _observation(self) -> dict[str, Any]:
        episode = self._episode
        cells = [cell.id for cell in self._board.cells]
        marks = np.zeros((4, len(cells)), np.uint8)
        responding = episode.phase == "response"
        pickable = self._tree.targets(tuple(episode.picked)) if responding else ()
        for plane, marked in enumerate(([episode.cursor] if responding else [], episode.picked,
                                        pickable, episode.last_cells)):
            for target in marked:
                if target in cells:
                    marks[plane, cells.index(target)] = 1
        mover = self._game.to_move(self._state)
        options = np.zeros(4, np.int8)
        options[:len(self._options(pickable))] = 1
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
                check_painter(painter)
            except ValueError as error:
                raise ValueError(f"{self._game.name}: piece {code!r}: {error}") from None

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
