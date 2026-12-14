"""Categories: what a problem is about, and which stage of a course teaches it.

A game that has a bank of problems lists their categories in ``categories.toml``, beside its
code. Each problem of the bank has one category (``labels["category"]``, with its
``labels["stage"]``), so a trial design can cross and match on it, and a course can teach one
category after another.

.. code-block:: toml

    [[category]]
    id = "tactics.fork"
    stage = 4
    title = "The fork"
    teaches = ["One piece attacks two at once.", "The other side can save only one."]
    themes = ["fork"]

The file is in the order in which a problem is given its category: it takes the first one
that fits. So a narrow category stands before a wide one. A key that this module does not
know (``themes`` above) is the game's own: its generator of problems reads it from
:attr:`Category.found`.
"""

from __future__ import annotations

import inspect
import re
import tomllib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .model import FORMATS, Problem

if TYPE_CHECKING:
    from ..game import Game

#: The file's name, in the game's folder.
FILE = "categories.toml"
#: The most letters a sentence of ``teaches`` has: it is written under the board, on two
#: lines at most.
SENTENCE = 140
_ID = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*(\.[a-z0-9]+(-[a-z0-9]+)*)*")
_OWN = ("id", "stage", "title", "teaches", "format")


@dataclass(frozen=True)
class Category:
    """One thing that problems are about.

    :ivar id: its name in labels and in designs: words in small letters, joined by ``-``,
        in parts joined by ``.`` (``mate.back-rank``).
    :ivar stage: the stage of the course that teaches it, from 0.
    :ivar title: its name for a person (``The fork``).
    :ivar teaches: the sentences that teach it, in the order a lesson says them.
    :ivar format: how its problems are answered, one of the formats of a problem.
    :ivar found: how its problems are found: the keys of its table that are the game's own.
    """

    id: str
    stage: int
    title: str
    teaches: tuple[str, ...]
    format: str = "play"
    found: Mapping[str, Any] = field(default_factory=dict)


def read(path: str | Path) -> tuple[Category, ...]:
    """The categories of a file, in its order.

    :raises ValueError: the file is not a list of categories, or one of them lacks a key,
        has one of the wrong kind, or has the id of another.
    """
    path = Path(path)
    with open(path, "rb") as file:
        try:
            tables = tomllib.load(file).get("category")
        except tomllib.TOMLDecodeError as error:
            raise ValueError(f"{path} is not TOML: {error}") from None
    if not isinstance(tables, list) or not tables:
        raise ValueError(f"{path} has no [[category]] table")
    made: list[Category] = []
    for table in tables:
        category = _category(table, f"{path}, category {table.get('id', len(made) + 1)!r}")
        if any(category.id == other.id for other in made):
            raise ValueError(f"{path} has two categories {category.id!r}")
        made.append(category)
    return tuple(made)


def _category(table: Mapping[str, Any], where: str) -> Category:
    for key in ("id", "stage", "title", "teaches"):
        if key not in table:
            raise ValueError(f"{where} has no {key}")
    name, stage, title, teaches = (table[key] for key in ("id", "stage", "title", "teaches"))
    if not isinstance(name, str) or not _ID.fullmatch(name):
        raise ValueError(f"{where}: an id is words in small letters and digits, joined by - "
                         f"and in parts joined by . (tactics.fork)")
    if isinstance(stage, bool) or not isinstance(stage, int) or stage < 0:
        raise ValueError(f"{where}: stage {stage!r} is no whole number from 0")
    if not isinstance(title, str) or not title.strip():
        raise ValueError(f"{where}: title {title!r} is no words")
    if (not isinstance(teaches, list) or not teaches
            or not all(isinstance(sentence, str) and sentence.strip() for sentence in teaches)):
        raise ValueError(f"{where}: teaches is a list of sentences, one or more")
    long = [sentence for sentence in teaches if len(sentence) > SENTENCE]
    if long:
        raise ValueError(f"{where}: a sentence has {len(long[0])} letters, over the "
                         f"{SENTENCE} that fit under a board: {long[0]!r}")
    form = table.get("format", "play")
    if form not in FORMATS:
        raise ValueError(f"{where}: format {form!r} is none of {', '.join(FORMATS)}")
    found = {key: value for key, value in table.items() if key not in _OWN}
    return Category(name, stage, title, tuple(teaches), form, found)


def check_labels(categories: Sequence[Category], problems: Iterable[Problem]) -> None:
    """Check what problems say of their categories: a problem that names one
    (``labels["category"]``) names one of ``categories``, and its ``labels["stage"]``, when
    it has one, is that category's.

    :raises ValueError: a problem names a category that is not listed, or a stage that is
        not its category's.
    """
    stages = {category.id: category.stage for category in categories}
    for problem in problems:
        named = problem.labels.get("category")
        if named is None:
            continue
        if named not in stages:
            raise ValueError(f"problem {problem.id!r} names the category {named!r}, which is "
                             f"none of the game's {len(stages)}")
        if problem.labels.get("stage", stages[named]) != stages[named]:
            raise ValueError(f"problem {problem.id!r} is of stage {problem.labels['stage']!r}, "
                             f"and its category {named!r} of stage {stages[named]}")


def file_of(game: Game) -> Path:
    """Where ``game`` lists its categories: ``categories.toml`` beside its code."""
    return Path(inspect.getfile(type(game))).parent / FILE


def categories_of(game: Game) -> tuple[Category, ...]:
    """The categories of ``game``, in the order a problem is given one; none when the game
    lists none.

    :raises ValueError: the game's file is not a list of categories.
    """
    path = file_of(game)
    return read(path) if path.is_file() else ()
