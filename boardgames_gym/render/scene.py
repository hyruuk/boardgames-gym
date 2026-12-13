"""What a frame shows, as data: the board, the pieces, the cursor, the picks, the words.

A :class:`Scene` holds everything the painter needs and nothing it has to work out, so two
frames are the same picture exactly when their scenes are equal. Tests compare scenes: pixels
can differ between two computers' font libraries, scenes cannot.
"""

from __future__ import annotations

from dataclasses import dataclass

from .layout import Spot


@dataclass(frozen=True)
class Option:
    """An option button's line in the strip.

    :ivar button: what the button is called on the participant's device (``1``, ``A``).
    :ivar text: what pressing it picks or answers.
    :ivar focused: whether the cycle buttons have stopped on it.
    """

    button: str
    text: str
    focused: bool = False


@dataclass(frozen=True)
class Scene:
    """One frame.

    :ivar size: the frame's width and height, in pixels.
    :ivar style: the board's style.
    :ivar unit: pixels from a cell to the next.
    :ivar board: the board's box: left, top, width, height.
    :ivar centre: where the fixation cross is drawn.
    :ivar strip: the strip's box.
    :ivar tile: a tile's width and height.
    :ivar spots: the cells, then the tiles.
    :ivar edges: lines between cells, by their ids.
    :ivar pieces: what stands where: target id, painter, count; in the order of ``spots``.
    :ivar cursor: the spot the cursor is on, or None when it is hidden.
    :ivar picked: the spots picked so far in the move being entered.
    :ivar pointed: the spots a problem points at: the cell to bring the cursor to, the cells
        a question is about.
    :ivar targets: the spots that can be picked now, when they are shown.
    :ivar blocked: the empty cells that cannot be picked now, when those are what is shown:
        where most empty cells can be picked, the few that cannot are the news.
    :ivar last_move: the cells of the move played last.
    :ivar counted: the cells that count for a side in a way the pieces do not show (a
        territory's points, a dead stone), each with that side's painter.
    :ivar marks: candidate moves: kind (``cell`` or ``arrow``), cells, label.
    :ivar options: the option buttons that do something now.
    :ivar keys: the tiles an option button picks now, each with the name of its button.
    :ivar prompt: the strip's words: whose move it is, a question.
    :ivar banner: a word that stands out: ``Pass?``, how the game ended.
    :ivar overlay: ``""``, or ``"fixation"``: nothing but a cross where the board's centre is.
    """

    size: tuple[int, int]
    style: str
    unit: int
    board: tuple[int, int, int, int]
    centre: tuple[int, int]
    strip: tuple[int, int, int, int]
    tile: tuple[int, int]
    spots: tuple[Spot, ...]
    edges: tuple[tuple[str, str], ...] = ()
    pieces: tuple[tuple[str, str, int], ...] = ()
    cursor: str | None = None
    picked: tuple[str, ...] = ()
    pointed: tuple[str, ...] = ()
    targets: tuple[str, ...] = ()
    blocked: tuple[str, ...] = ()
    last_move: tuple[str, ...] = ()
    counted: tuple[tuple[str, str], ...] = ()
    marks: tuple[tuple[str, tuple[str, ...], str], ...] = ()
    options: tuple[Option, ...] = ()
    keys: tuple[tuple[str, str], ...] = ()
    prompt: str = ""
    banner: str = ""
    overlay: str = ""
