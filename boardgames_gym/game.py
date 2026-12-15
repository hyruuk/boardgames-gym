"""The game interface: what a board game gives the core, and the registry of games and envs.

A game is one folder under ``boardgames_gym/games/`` holding a :class:`Game`: its rules, its
notation, its board and its pieces. The core (the env, the buttons, the pictures, the problems,
the bots) knows no game: it asks a :class:`Game` and nothing else. ``games/go`` is a whole
example, and ``docs/add-a-game.md`` the steps.

A game's state is its own business: the core holds it, hands it back and never looks inside.
What the core relies on (each is checked by ``boardgames_gym.testing``):

* the functions are pure: they change no state they are given, and read no clock, no file, no
  environment variable and no global;
* ``legal_moves`` gives the same moves in the same order in every process: nothing is ordered by
  iterating over a set;
* ``decode(encode(state))`` encodes to the same text;
* the pick paths of a state's legal moves are all different, and none starts another;
* every cell and tile of the board is reached from every other with the four directions.
"""

from __future__ import annotations

import abc
import importlib
import importlib.metadata
import inspect
import pkgutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Final

import gymnasium
import numpy as np

#: What :meth:`Game.to_move` returns when the next move is drawn, not chosen: dice.
CHANCE: Final = -1
#: How a board is drawn: squares to stand in, a plain grid of them, lines to stand on, hexagons.
BOARD_STYLES = ("squares", "grid", "lines", "hex")
#: The entry point group a package outside this one names its games in.
ENTRY_POINT_GROUP = "boardgames_gym.games"

#: A game's state: whatever its game makes of it.
State = Any


@dataclass(frozen=True)
class Cell:
    """One place of the board that the cursor can stand on.

    :ivar id: its name in moves and picks (``e4``).
    :ivar x: where it is, in cells from the left.
    :ivar y: where it is, in cells from the top.
    :ivar mark: a decoration drawn under the pieces: ``"star"`` (a star point), or "".
    """

    id: str
    x: float
    y: float
    mark: str = ""


@dataclass(frozen=True)
class Tile:
    """A target beside the board that the cursor can stand on: ``pass``, a piece in hand.

    :ivar label: what is written on it.
    """

    id: str
    label: str


@dataclass(frozen=True)
class Zone:
    """A target made of several cells: a column to drop a disc in. Selecting on any of its
    cells picks it."""

    id: str
    cells: tuple[str, ...]


@dataclass(frozen=True)
class Choice:
    """A target with no place, picked with an option button: the piece a pawn becomes.

    :ivar label: what is written beside its button.
    """

    id: str
    label: str


@dataclass(frozen=True)
class Board:
    """What a game is played on, the same for every state of one set of rules.

    :ivar cells: the places, in the order the observation gives them.
    :ivar edges: lines drawn between cells, by their ids, on boards that are graphs.
    :ivar style: one of :data:`BOARD_STYLES`.
    :ivar flip_for: the players who see the board turned half a turn (black, in chess).
    :raises ValueError: two targets have one id, a zone or an edge names no cell, or the style
        is none of :data:`BOARD_STYLES`.
    """

    cells: tuple[Cell, ...]
    tiles: tuple[Tile, ...] = ()
    zones: tuple[Zone, ...] = ()
    choices: tuple[Choice, ...] = ()
    edges: tuple[tuple[str, str], ...] = ()
    style: str = "squares"
    flip_for: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not self.cells:
            raise ValueError("a board with no cell")
        if self.style not in BOARD_STYLES:
            raise ValueError(f"board style {self.style!r}: one of {list(BOARD_STYLES)}")
        ids = [target.id for target in (*self.cells, *self.tiles, *self.zones, *self.choices)]
        twice = sorted({target for target in ids if ids.count(target) > 1})
        if twice:
            raise ValueError(f"board ids given twice: {twice}")
        cells = {cell.id for cell in self.cells}
        for zone in self.zones:
            unknown = [cell for cell in zone.cells if cell not in cells]
            if unknown or not zone.cells:
                raise ValueError(f"zone {zone.id!r} names no cell of the board: {unknown}")
        for edge in self.edges:
            if len(edge) != 2 or edge[0] not in cells or edge[1] not in cells:
                raise ValueError(f"edge {edge!r} does not join two cells of the board")

    @property
    def targets(self) -> tuple[str, ...]:
        """Every id a pick may name: cells, tiles, zones and choices."""
        return tuple(target.id for target in (*self.cells, *self.tiles, *self.zones,
                                              *self.choices))


@dataclass(frozen=True)
class Piece:
    """What stands on a cell, a tile or a zone.

    :ivar code: its kind, one of the game's :attr:`Game.piece_codes`.
    :ivar count: how many of them (seeds in a pit, pieces in hand).
    """

    code: str
    count: int = 1


@dataclass(frozen=True)
class Result:
    """How a game ended.

    :ivar winner: the winning player, or None for a draw.
    :ivar reason: in a word or two, for the screen and the log (``checkmate``).
    :ivar scores: each player's score, in games that count one.
    """

    winner: int | None
    reason: str
    scores: tuple[float, ...] | None = None


@dataclass(frozen=True)
class Mark:
    """How a move is pointed at on the board, as a candidate of a multiple choice.

    :ivar kind: ``"cell"`` (a placement: its cell), or ``"arrow"`` (a movement: from, to).
    :ivar cells: the cells it is drawn on.
    """

    kind: str
    cells: tuple[str, ...]


class Game(abc.ABC):
    """A board game: its rules, its notation, its board and its pieces.

    A subclass takes its rules as keyword arguments (a board's size, a variant), refuses the
    ones it cannot play with a :class:`ValueError`, and says its ``name``, its ``piece_codes``
    and the methods marked required; every other method has a default that suits a game whose
    moves are each one cell.
    """

    #: The registry key: the folder's name under ``games/``. Required.
    name: ClassVar[str]
    #: How many players take turns.
    players: ClassVar[int] = 2
    #: Each player's name, as the screen and the log give it.
    player_names: ClassVar[tuple[str, ...]] = ("first", "second")
    #: Each piece code's painter: ``"disc:black"``, ``"stone:white"``, ``"letter:K"``, or
    #: ``"sprite:wK"`` for the picture ``wK.png`` of the game's :attr:`sprites` folder.
    #: Required.
    piece_codes: ClassVar[Mapping[str, str]]
    #: The folder of the game's pictures, from the folder of its code.
    sprites: ClassVar[str] = "assets"
    #: A playout with more moves than this is a bug of the game's.
    max_plies: ClassVar[int] = 10_000
    #: The rules a menu offers a player to change, each with the values to choose among.
    menu: ClassVar[Mapping[str, tuple[Any, ...]]] = {}
    #: The game's own bots, by name: each is called with the game and returns a bot.
    bots: ClassVar[Mapping[str, Callable[..., Any]]] = {}
    #: The opponents a menu offers for this game, as bot specs, the weakest first; none for
    #: the general ones. A menu starts on the middle one, or on the nearest to it that this
    #: computer can play (a bot may need a program that is not there).
    opponents: ClassVar[tuple[str, ...]] = ()
    #: The opponents of the game's own staircase, as bot specs, the weakest first: what a
    #: menu plays when "staircase" is chosen for the opponent. None for a game without one.
    staircase: ClassVar[tuple[str, ...]] = ()
    #: Questions about a state that the rules answer with yes or no, by name: the words
    #: asked, with ``{side}`` where the name of the player to move goes. :meth:`judge`
    #: answers them, and a trial design asks them of the positions of a bank.
    judgements: ClassVar[Mapping[str, str]] = {}

    # ---- rules -------------------------------------------------------------------------

    @abc.abstractmethod
    def describe(self) -> dict[str, Any]:
        """The rules this game was made with, as JSON's types: ``type(self)(**describe())``
        is the same game. Required."""

    @abc.abstractmethod
    def initial(self) -> State:
        """The state a game starts from. A start that is drawn (Chess960) is a first move of
        :data:`CHANCE`. Required."""

    @abc.abstractmethod
    def encode(self, state: State) -> str:
        """The state as one line of text, the same text for the same state: what the log, a
        problem and a savestate hold. Required."""

    @abc.abstractmethod
    def decode(self, text: str) -> State:
        """The state that ``text`` encodes. Required.

        :raises ValueError: ``text`` encodes no state of this game.
        """

    @abc.abstractmethod
    def to_move(self, state: State) -> int | None:
        """The player to move, :data:`CHANCE` when the next move is drawn, or None when the
        game is over. Required."""

    @abc.abstractmethod
    def legal_moves(self, state: State) -> list[str]:
        """The moves that may be played now, in the game's own notation, in an order that never
        changes; none when the game is over. Required."""

    @abc.abstractmethod
    def apply(self, state: State, move: str) -> State:
        """The state after ``move``, a new one: ``state`` is left as it was. Required.

        :raises ValueError: ``move`` is not legal in ``state``.
        """

    @abc.abstractmethod
    def result(self, state: State) -> Result | None:
        """How the game ended, or None while it is played. Required."""

    def chance_outcomes(self, state: State) -> list[tuple[str, int]]:
        """What may be drawn now, each move with its weight, in an order that never changes.
        Needed by a game whose :meth:`to_move` ever returns :data:`CHANCE`.

        :raises NotImplementedError: the game draws nothing.
        """
        raise NotImplementedError(f"{self.name} draws no move")

    def forced(self, state: State) -> str | None:
        """The move the core plays by itself, with no pick: a pass that is the only move. None
        when the player chooses."""
        return None

    # ---- input -------------------------------------------------------------------------

    def picks(self, state: State, move: str) -> tuple[str, ...]:
        """The targets a participant picks, in order, to play ``move``: a piece's cell then
        where it goes, then a choice. The default suits a move that is one target's id."""
        return (move,)

    def pick_paths(self, state: State, move: str) -> tuple[tuple[str, ...], ...]:
        """Every order of picks that plays ``move``, when there are several (two checkers
        moved in either order)."""
        return (self.picks(state, move),)

    def confirm(self, state: State, move: str) -> bool:
        """Whether ``move`` asks "sure?" before it is played: a pass."""
        return False

    def question(self, state: State, move: str) -> str:
        """The words a move that asks "sure?" is asked with. The default is the move's label
        and a question mark; a game may say what the move would do (the count a pass would
        leave)."""
        return f"{self.move_label(state, move)}?"

    def neighbour(self, board: Board, target: str, direction: str) -> str | None:
        """Where the cursor goes from ``target`` in ``direction`` (``up``, ``down``, ``left``,
        ``right``, on the board as the game gave it: up is towards a smaller ``y``), when the
        game knows better than the geometry; None to leave it to the geometry."""
        return None

    # ---- display -----------------------------------------------------------------------

    @abc.abstractmethod
    def board(self) -> Board:
        """What the game is played on. It follows from the rules alone, never from a state.
        Required."""

    @abc.abstractmethod
    def pieces(self, state: State) -> Mapping[str, Piece | str]:
        """What stands where: by cell, tile or zone id, a :class:`Piece` or its code alone.
        Required."""

    def preview(self, state: State, picked: tuple[str, ...]) -> Mapping[str, Piece | str] | None:
        """What stands where part-way through a move, after ``picked``: a checker on the
        square it has jumped to. None to show the state as it is."""
        return None

    def mark_move(self, state: State, move: str) -> Mark:
        """How ``move`` is pointed at as a candidate. The default: an arrow from the first
        cell picked to the last when it picks several; the cell or the tile of a move that
        picks one; and for a move that picks neither (a disc dropped in a column), the first
        cell it changes."""
        board = self.board()
        cells = {cell.id for cell in board.cells}
        picks = self.picks(state, move)
        on_cells = [pick for pick in picks if pick in cells]
        if len(on_cells) >= 2:
            return Mark("arrow", (on_cells[0], on_cells[-1]))
        tiles = {tile.id for tile in board.tiles}
        on_spots = [pick for pick in picks if pick in cells or pick in tiles]
        return Mark("cell", tuple(on_spots[:1] or changed_cells(self, state, move)[:1]))

    def move_label(self, state: State, move: str) -> str:
        """``move`` as the screen writes it."""
        return move

    def counted(self, state: State, move: str | None = None) -> Mapping[str, str]:
        """The cells that count for a side in a way the pieces do not show, each with the
        piece code of that side: the empty points of a territory, a stone that is dead. The
        frame shows a small piece of that code on each. With ``move``, a move that asks
        "sure?", they are the cells that would count if it were played."""
        return {}

    # ---- observation -------------------------------------------------------------------

    def observation_space(self) -> gymnasium.spaces.Box:
        """The space of :meth:`observe`. The default has one plane a piece code, holding how
        many of them stand on each cell: ``(codes, rows, columns)`` on a board that is a full
        grid, ``(codes, cells)`` otherwise."""
        return gymnasium.spaces.Box(0, 255, (len(self.piece_codes), *grid_shape(self.board())),
                                    np.uint8)

    def observe(self, state: State) -> np.ndarray:
        """The pieces on the board's cells as numbers, for an agent."""
        board = self.board()
        codes = list(self.piece_codes)
        planes = np.zeros((len(codes), len(board.cells)), np.uint8)
        where = {cell.id: index for index, cell in enumerate(board.cells)}
        for target, piece in self.pieces(state).items():
            if target in where:
                piece = as_piece(piece)
                planes[codes.index(piece.code), where[target]] = min(piece.count, 255)
        return planes.reshape(len(codes), *grid_shape(board))

    # ---- bots and problems -------------------------------------------------------------

    def evaluate(self, state: State, player: int) -> float:
        """How good ``state`` is for ``player``, for the bots that search. Without it a game
        has the bots that need none.

        :raises NotImplementedError: the game has no evaluation.
        """
        raise NotImplementedError(f"{self.name} has no evaluation")

    def features(self, state: State) -> dict[str, float | int | str]:
        """What a trial design may match problems on: counts of pieces, of legal moves."""
        return {}

    def judge(self, state: State, judgement: str) -> bool:
        """The answer to one of :attr:`judgements` in ``state``, by the rules alone.

        :raises ValueError: ``judgement`` is none of the game's.
        """
        raise ValueError(f"{self.name} has no judgement {judgement!r}: "
                         f"{sorted(self.judgements)}")


def changed_cells(game: Game, state: State, move: str) -> tuple[str, ...]:
    """The cells on which something else stands once ``move`` is played, in the board's
    order."""
    before, after = game.pieces(state), game.pieces(game.apply(state, move))
    return tuple(cell.id for cell in game.board().cells
                 if before.get(cell.id) != after.get(cell.id))


def sprite_file(game: str, name: str) -> Path:
    """The file of the picture ``name`` of the registered game ``game``.

    :raises ValueError: no game has the name.
    """
    load_games()
    if game not in _GAMES:
        raise ValueError(f"no game {game!r}: one of {sorted(_GAMES)}")
    return Path(inspect.getfile(_GAMES[game])).parent / _GAMES[game].sprites / f"{name}.png"


def as_piece(piece: Piece | str) -> Piece:
    """``piece`` as a :class:`Piece`: a code alone is one of them."""
    return piece if isinstance(piece, Piece) else Piece(piece)


def grid_shape(board: Board) -> tuple[int, ...]:
    """``(rows, columns)`` when the board's cells fill a grid row by row, in order;
    ``(cells,)`` otherwise."""
    xs = sorted({cell.x for cell in board.cells})
    ys = sorted({cell.y for cell in board.cells})
    in_rows = [(y, x) for y in ys for x in xs]
    if [(cell.y, cell.x) for cell in board.cells] == in_rows:
        return (len(ys), len(xs))
    return (len(board.cells),)


# ---- the registry ----------------------------------------------------------------------

_GAMES: dict[str, type[Game]] = {}
_ENVS: dict[str, tuple[str, dict[str, Any]]] = {}
_loaded = False


def register_game(game: type[Game]) -> type[Game]:
    """Add ``game`` to the registry under its ``name``; usable as a class decorator.

    :raises ValueError: the class has no ``name`` or no ``piece_codes``, or another game has
        the name.
    """
    name = getattr(game, "name", None)
    if not isinstance(name, str) or not name.isidentifier():
        raise ValueError(f"{game.__qualname__}: its name {name!r} is not a plain word")
    if not getattr(game, "piece_codes", None):
        raise ValueError(f"game {name!r} has no piece_codes")
    if len(game.player_names) != game.players:
        raise ValueError(f"game {name!r}: {game.players} players, "
                         f"{len(game.player_names)} player_names")
    known = _GAMES.get(name)
    if known is not None and (known.__module__, known.__qualname__) != (
            game.__module__, game.__qualname__):
        raise ValueError(f"game {name!r} is already {known.__module__}.{known.__qualname__}")
    _GAMES[name] = game
    return game


def register_env(env_id: str, game: str, **rules: Any) -> None:
    """Register ``env_id`` with Gymnasium as ``game`` played with ``rules``.

    :raises ValueError: ``game`` is not registered, or ``env_id`` is already another env.
    """
    if game not in _GAMES:
        raise ValueError(f"env {env_id!r}: no game {game!r}; register_game comes first")
    if env_id in _ENVS:
        if _ENVS[env_id] != (game, rules):
            raise ValueError(f"env {env_id!r} is already {_ENVS[env_id]}")
        return
    _ENVS[env_id] = (game, rules)
    gymnasium.register(id=env_id, entry_point="boardgames_gym.env:BoardEnv",
                       kwargs={"game": game, **rules})


def load_games() -> None:
    """Import every game: the ones under ``boardgames_gym.games``, and the ones other
    packages name in the entry point group :data:`ENTRY_POINT_GROUP`. Each registers itself
    as it is imported."""
    global _loaded
    if _loaded:
        return
    _loaded = True
    from . import games as shipped
    for module in sorted(pkgutil.iter_modules(shipped.__path__), key=lambda module: module.name):
        importlib.import_module(f"{shipped.__name__}.{module.name}")
    entries = importlib.metadata.entry_points(group=ENTRY_POINT_GROUP)
    for entry in sorted(entries, key=lambda entry: entry.name):
        entry.load()


def games() -> tuple[str, ...]:
    """The names of the registered games, in alphabetical order."""
    load_games()
    return tuple(sorted(_GAMES))


def envs() -> dict[str, tuple[str, dict[str, Any]]]:
    """The registered env ids, each with its game's name and rules."""
    load_games()
    return {env_id: (game, dict(rules)) for env_id, (game, rules) in sorted(_ENVS.items())}


def make_game(name: str, **rules: Any) -> Game:
    """The registered game ``name``, made with ``rules``.

    :raises ValueError: no game has the name, or the game refuses the rules.
    """
    load_games()
    if name not in _GAMES:
        raise ValueError(f"no game {name!r}: one of {list(games())}")
    try:
        return _GAMES[name](**rules)
    except TypeError as error:
        raise ValueError(f"game {name!r}: {error}") from None
