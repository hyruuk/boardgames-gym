"""What a problem is, and what a pack is: plain data, checked when it is read.

A problem has one of four formats, by how it is answered:

``play``
    The participant plays the moves of ``line`` that are theirs, with the cursor; the script
    answers with the others. Passed when the line is played to its end.
``choice``
    Two to four ``candidates`` are marked on the board, each with the name of an option
    button; the participant presses one. Passed when it is the correct one.
``judge``
    A ``question`` about the position, answered yes or no with two option buttons. Passed
    when the answer is ``answer``.
``locate``
    A ``target`` is marked; the participant brings the cursor to it and selects. It asks
    nothing of the game: the same presses as a move, and no move to think of.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..game import CHANCE, Game

#: The formats of a problem, by how it is answered.
FORMATS = ("play", "choice", "judge", "locate")
#: What a problem of a bank is kept for, named in its ``labels["pool"]``: a course teaches
#: with ``teach``, ``more`` is for practice beside it, and ``test`` is for trials alone, so
#: that a trial is a problem no participant has practised.
POOLS = ("teach", "more", "test")
#: How an attempt may end.
OUTCOMES = ("passed", "failed")
#: Why an attempt ended: the answer was right, or wrong in the way of its format, or late.
REASONS = ("solved", "wrong_move", "wrong_choice", "wrong_answer", "wrong_target", "timeout")
#: The keys a problem's entry in a file may have.
_KEYS = ("id", "format", "position", "setup", "line", "accept", "any_win", "candidates",
         "question", "answer", "marks", "target", "prompt", "time_limit", "base_id",
         "difficulty", "covariates", "labels", "provenance")


@dataclass(frozen=True)
class Candidate:
    """One of the moves a ``choice`` problem offers."""

    move: str
    correct: bool = False


@dataclass(frozen=True)
class Problem:
    """A position and what counts as solving it.

    :ivar id: its name in its pack.
    :ivar format: one of :data:`FORMATS`.
    :ivar position: the state the attempt starts from, as the game's text.
    :ivar setup: moves the script plays before the participant answers, each shown as it is
        played: the opponent's last move.
    :ivar line: ``play``: the moves that solve it, in order: the participant plays the ones
        that are theirs to choose, the script the others. The last is the participant's.
    :ivar accept: ``play``: other moves that are right for the participant's last move.
    :ivar any_win: ``play``: whether any move that wins the game at once is right, whenever
        it is played.
    :ivar candidates: ``choice``: the moves offered, in the order of the option buttons.
    :ivar question: ``judge``: what is asked.
    :ivar answer: ``judge``: the right answer.
    :ivar marks: cells and tiles pointed at on the board: with a question, or where a move
        goes.
    :ivar target: ``locate``: the cell or tile to bring the cursor to.
    :ivar prompt: the words shown with the position, when the format's own do not suit.
    :ivar time_limit: seconds to answer in, when this problem has its own.
    :ivar base_id: the problem this one was made from (by a transform, or as another
        format), for telling repeats; its own id otherwise.
    :ivar difficulty: how hard it is: a rating and what it is based on.
    :ivar covariates: what a trial design may match it on.
    :ivar labels: what it is about (themes), and the cell of a design it is in.
    :ivar provenance: where it comes from: source, licence, generator and its seed.
    :raises ValueError: the format is unknown, or a field its format needs is missing or
        wrong in itself. Whether it fits a game is :func:`check`'s to say.
    """

    id: str
    position: str
    format: str = "play"
    setup: tuple[str, ...] = ()
    line: tuple[str, ...] = ()
    accept: tuple[str, ...] = ()
    any_win: bool = False
    candidates: tuple[Candidate, ...] = ()
    question: str = ""
    answer: bool | None = None
    marks: tuple[str, ...] = ()
    target: str = ""
    prompt: str = ""
    time_limit: float | None = None
    base_id: str = ""
    difficulty: Mapping[str, Any] = field(default_factory=dict)
    covariates: Mapping[str, Any] = field(default_factory=dict)
    labels: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("setup", "line", "accept", "marks", "candidates"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if not self.base_id:
            object.__setattr__(self, "base_id", self.id)
        wrong = self._wrong_in_itself()
        if wrong:
            raise ValueError(f"problem {self.id!r}: {wrong}")

    def _wrong_in_itself(self) -> str:
        """What is wrong with the problem whatever its game, or ""."""
        if not isinstance(self.id, str) or not self.id or any(c.isspace() for c in self.id):
            return "its id is a word, with no space"
        if self.format not in FORMATS:
            return f"format {self.format!r}: one of {list(FORMATS)}"
        if not isinstance(self.position, str) or not self.position:
            return "it has no position"
        if self.time_limit is not None and (isinstance(self.time_limit, bool) or not isinstance(
                self.time_limit, (int, float)) or self.time_limit <= 0):
            return f"time_limit {self.time_limit!r}: a positive number of seconds"
        if self.format == "play" and not self.line:
            return "a play problem needs a line: the moves that solve it"
        if self.format == "choice":
            moves = [candidate.move for candidate in self.candidates]
            if not 2 <= len(moves) <= 4 or len(set(moves)) != len(moves):
                return "a choice problem needs two to four different candidates"
            if sum(candidate.correct for candidate in self.candidates) != 1:
                return "a choice problem needs exactly one correct candidate"
        if self.format == "judge" and (not self.question or not isinstance(self.answer, bool)):
            return "a judge problem needs a question and an answer, true or false"
        if self.format == "locate" and not self.target:
            return "a locate problem needs a target"
        return ""

    @property
    def asked(self) -> int:
        """How many times the participant answers: each of their moves of a ``play`` line,
        once otherwise."""
        return (len(self.line) + 1) // 2 if self.format == "play" else 1

    @property
    def scripted(self) -> int:
        """How many moves the script plays: the setup, and its answers in a ``play`` line."""
        return len(self.setup) + (len(self.line) // 2 if self.format == "play" else 0)

    def record(self) -> dict[str, Any]:
        """The problem as plain data, with only what differs from a bare problem of its
        format: what :func:`problem_from` takes back, and what a file holds."""
        bare = Problem.__dataclass_fields__
        record: dict[str, Any] = {"id": self.id, "format": self.format,
                                  "position": self.position}
        for name in _KEYS[3:]:
            value = getattr(self, name)
            if name == "base_id" and value == self.id:
                continue
            default = bare[name].default if bare[name].default_factory is None else None
            if name == "candidates":
                value = [{"move": candidate.move, **({"correct": True} if candidate.correct
                                                     else {})} for candidate in value]
            elif isinstance(value, tuple):
                value = list(value)
            elif isinstance(value, Mapping):
                value = dict(value)
            if value not in (default, [], {}, "", None, False) or (
                    name == "answer" and value is False):
                record[name] = value
        return record


def problem_from(entry: Mapping[str, Any]) -> Problem:
    """The problem that ``entry`` describes: a table of a pack's file, or an item of a list
    given to the env.

    :raises ValueError: a key is none of a problem's, or the problem is wrong in itself.
    """
    if not isinstance(entry, Mapping):
        raise ValueError(f"a problem is a table of keys and values, not {entry!r}")
    unknown = sorted(set(entry) - set(_KEYS))
    if unknown:
        raise ValueError(f"problem {entry.get('id', '?')!r}: unknown keys {unknown}; a problem "
                         f"has {list(_KEYS)}")
    if "id" not in entry or "position" not in entry:
        raise ValueError(f"a problem needs an id and a position: {dict(entry)!r}")
    values = dict(entry)
    try:
        values["candidates"] = tuple(
            Candidate(candidate["move"], bool(candidate.get("correct", False)))
            for candidate in values.get("candidates", ()))
    except (KeyError, TypeError, AttributeError):
        raise ValueError(f"problem {entry['id']!r}: each candidate is a table with a move, "
                         f"and correct = true for the right one") from None
    for name in ("setup", "line", "accept", "marks"):
        if isinstance(values.get(name, ()), str) or not isinstance(values.get(name, ()),
                                                                  Sequence):
            raise ValueError(f"problem {entry['id']!r}: {name} is a list")
    return Problem(**values)


@dataclass(frozen=True)
class Pack:
    """An ordered list of problems.

    :ivar name: what the pack is called: its file's name, or ``inline`` for a list given to
        the env.
    :ivar header: what its file says of the whole pack: title, description, the game and the
        rules it is for, licence, sources.
    :ivar sha256: the hash of the file's bytes, or of the list as JSON: what tells two packs
        of one name apart.
    :raises ValueError: the pack is empty, or two of its problems have one id.
    """

    name: str
    problems: tuple[Problem, ...]
    header: Mapping[str, Any] = field(default_factory=dict)
    sha256: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "problems", tuple(self.problems))
        if not self.problems:
            raise ValueError(f"pack {self.name!r} has no problem")
        counted = Counter(problem.id for problem in self.problems)
        twice = sorted(one for one, count in counted.items() if count > 1)
        if twice:
            raise ValueError(f"pack {self.name!r}: ids given twice: {twice[:5]}")
        if not self.sha256:
            canonical = json.dumps([problem.record() for problem in self.problems],
                                   sort_keys=True, separators=(",", ":"))
            object.__setattr__(self, "sha256", hashlib.sha256(canonical.encode()).hexdigest())

    def index(self, problem: int | str) -> int:
        """The place in the pack of the problem that ``problem`` names: its id, or its place.

        :raises ValueError: the pack has no such problem.
        """
        if isinstance(problem, int) and not isinstance(problem, bool):
            if 0 <= problem < len(self.problems):
                return problem
        elif isinstance(problem, str):
            for place, one in enumerate(self.problems):
                if one.id == problem:
                    return place
        raise ValueError(f"pack {self.name!r} has no problem {problem!r}: it has "
                         f"{len(self.problems)}, the first {self.problems[0].id!r}")


def check(game: Game, problem: Problem) -> None:
    """Refuse a problem that does not fit ``game``: a position that is none of its states, a
    move that is not legal where it is played, a target that is not on its board.

    :raises ValueError: the problem does not fit the game; the message says where.
    """
    def wrong(what: str) -> ValueError:
        return ValueError(f"problem {problem.id!r}: {what}")

    try:
        state = game.decode(problem.position)
    except ValueError as error:
        raise wrong(f"its position is no state of {game.name}: {error}") from None
    for move in problem.setup:
        if move not in game.legal_moves(state):
            raise wrong(f"setup move {move!r} is not legal in {game.encode(state)!r}")
        state = game.apply(state, move)
    mover = game.to_move(state)
    spots = {target.id for target in (*game.board().cells, *game.board().tiles)}
    unknown = [mark for mark in problem.marks if mark not in spots]
    if unknown:
        raise wrong(f"marks {unknown} are no cells or tiles of the board")
    if problem.format == "locate":
        if problem.target not in spots:
            raise wrong(f"target {problem.target!r} is no cell or tile of the board")
        return
    if problem.format == "judge":
        return
    if mover is None or mover == CHANCE:
        raise wrong(f"nobody is to move in {game.encode(state)!r}, after its setup")
    if problem.format == "choice":
        illegal = [candidate.move for candidate in problem.candidates
                   if candidate.move not in game.legal_moves(state)]
        if illegal:
            raise wrong(f"candidates {illegal} are not legal in {game.encode(state)!r}")
        return
    before, by = state, "script"
    for ply, move in enumerate(problem.line):
        if move not in game.legal_moves(state):
            raise wrong(f"move {ply + 1} of its line, {move!r}, is not legal in "
                        f"{game.encode(state)!r}")
        before, by = state, mover_of(game, state, mover)
        state = game.apply(state, move)
    if by != "participant":
        raise wrong("its line ends on a move that is not the participant's")
    illegal = [move for move in problem.accept if move not in game.legal_moves(before)]
    if illegal:
        raise wrong(f"accepted moves {illegal} are not legal in {game.encode(before)!r}, "
                    f"where the last move is played")


def mover_of(game: Game, state: Any, solver: int) -> str:
    """Who plays the next move of a problem's line in ``state``: the ``participant`` when it
    is the solver's turn and they have a choice, the ``script`` otherwise (the other
    player's moves, drawn moves as the problem recorded them, and moves with no choice)."""
    if game.to_move(state) == solver and game.forced(state) is None:
        return "participant"
    return "script"
