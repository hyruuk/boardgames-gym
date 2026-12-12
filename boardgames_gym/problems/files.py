"""Packs as files: reading them, writing them, and finding the ones a game ships.

A pack is read from three kinds of file:

* ``.toml``, to write by hand: a ``[pack]`` table (title, description, ``game`` and the
  ``rules`` it is for, licence, sources), then one ``[[problem]]`` table a problem;
* ``.jsonl``, written by tools: a first line ``{"pack": {...}}``, then one problem a line;
* ``.jsonl.gz``, the same, compressed, for the large ones.

A game's own packs are the files of the ``packs`` folder beside its code, each named by its
file's name without the ending.
"""

from __future__ import annotations

import gzip
import hashlib
import inspect
import json
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..game import Game
from .model import Pack, Problem, check, problem_from

#: The endings of the files a pack is read from.
ENDINGS = (".toml", ".jsonl", ".jsonl.gz")
#: A pack with more problems than this is checked against its game problem by problem, as
#: each is played, and not whole when the env is made.
CHECKED_WHOLE = 2000


#: The packs read so far, by file, with the file's size and the time it was last written: a
#: file is read once for as long as it stays the same, however many envs play it.
_READ: dict[str, tuple[tuple[int, int], Pack]] = {}


def load(path: str | Path) -> Pack:
    """The pack that the file at ``path`` holds.

    :raises ValueError: the file is not there, has none of :data:`ENDINGS`, or does not hold
        a pack.
    """
    path = Path(path)
    ending = next((ending for ending in ENDINGS if path.name.endswith(ending)), None)
    if ending is None:
        raise ValueError(f"pack file {str(path)!r}: its name ends with one of {list(ENDINGS)}")
    try:
        written = path.stat()
        stamp, key = (written.st_size, written.st_mtime_ns), str(path.resolve())
        if key in _READ and _READ[key][0] == stamp:
            return _READ[key][1]
        _READ[key] = (stamp, _read(path, ending))
        return _READ[key][1]
    except OSError as error:
        raise ValueError(f"pack file {str(path)!r}: {error.strerror}") from None
    except (ValueError, UnicodeDecodeError, AttributeError, TypeError) as error:
        raise ValueError(f"pack file {str(path)!r}: {error}") from None


def _read(path: Path, ending: str) -> Pack:
    """Read and check the pack file at ``path``, whose name ends with ``ending``."""
    content = path.read_bytes()
    if ending == ".jsonl.gz":
        # What is hashed is what the file holds, not how it was compressed.
        content = gzip.decompress(content)
    if ending == ".toml":
        document = tomllib.loads(content.decode())
        header, entries = document.get("pack", {}), document.get("problem", [])
        extra = sorted(set(document) - {"pack", "problem"})
        if extra:
            raise ValueError(f"unknown tables {extra}; a pack has [pack] and [[problem]]")
    else:
        lines = [json.loads(line) for line in content.decode().splitlines() if line.strip()]
        if not lines or set(lines[0]) != {"pack"}:
            raise ValueError('its first line is {"pack": {...}}')
        header, entries = lines[0]["pack"], lines[1:]
    problems = tuple(problem_from(entry) for entry in entries)
    return Pack(path.name.removesuffix(ending), problems, header,
                hashlib.sha256(content).hexdigest())


def save(path: str | Path, problems: Sequence[Problem], header: Mapping[str, Any]) -> Pack:
    """Write ``problems`` and their pack's ``header`` to ``path``, a ``.jsonl`` or a
    ``.jsonl.gz`` file, the same bytes each time for the same problems; return the pack as
    it is read back.

    :raises ValueError: ``path`` has neither ending.
    """
    path = Path(path)
    lines = [json.dumps({"pack": dict(header)}, sort_keys=True, ensure_ascii=False)]
    lines += [json.dumps(problem.record(), ensure_ascii=False) for problem in problems]
    content = ("\n".join(lines) + "\n").encode()
    if path.name.endswith(".jsonl.gz"):
        content = gzip.compress(content, mtime=0)
    elif not path.name.endswith(".jsonl"):
        raise ValueError(f"pack file {str(path)!r}: a pack is written as .jsonl or .jsonl.gz")
    path.write_bytes(content)
    return load(path)


def shipped(game: Game) -> dict[str, Path]:
    """The packs that ``game`` ships, by name: the files of the ``packs`` folder beside its
    code."""
    folder = Path(inspect.getfile(type(game))).parent / "packs"
    if not folder.is_dir():
        return {}
    found = {path.name.removesuffix(ending): path
             for path in sorted(folder.iterdir()) for ending in ENDINGS
             if path.name.endswith(ending)}
    return dict(sorted(found.items()))


def find(game: Game, problems: str | Path | Sequence[Mapping[str, Any]]) -> Pack:
    """The pack that ``problems`` names for ``game``: one of its own packs by name, a file by
    its path, or the problems themselves as a list of tables.

    The pack has to be for this game and these rules, when its header says which; and each of
    its problems has to fit the game (a pack of more than :data:`CHECKED_WHOLE` problems is
    checked as it is played).

    :raises ValueError: no such pack, or it is not for this game.
    """
    if isinstance(problems, (str, Path)):
        own = shipped(game)
        if str(problems) in own:
            pack = load(own[str(problems)])
        elif Path(problems).is_file():
            pack = load(problems)
        else:
            raise ValueError(f"problems {str(problems)!r}: neither a pack of {game.name}'s "
                             f"({sorted(own)}) nor a file")
    elif isinstance(problems, Sequence) and not isinstance(problems, (bytes, bytearray)):
        pack = Pack("inline", tuple(problem_from(entry) for entry in problems))
    else:
        raise ValueError(f"problems {problems!r}: a pack's name, a file's path, or a list of "
                         f"problems")
    if not is_for(game, pack):
        raise ValueError(f"pack {pack.name!r} is for {pack.header.get('game')} with "
                         f"{dict(pack.header.get('rules', {}))}, not for {game.name} with "
                         f"{game.describe()}")
    if len(pack.problems) <= CHECKED_WHOLE:
        check_all(game, pack)
    return pack


def is_for(game: Game, pack: Pack) -> bool:
    """Whether ``pack`` is for ``game`` with its rules: its header names the game, and each
    rule it gives is the game's. A header that says neither is for any game."""
    described = game.describe()
    return pack.header.get("game", game.name) == game.name and all(
        described.get(rule) == value for rule, value in pack.header.get("rules", {}).items())


def check_all(game: Game, pack: Pack) -> None:
    """Check every problem of ``pack`` against ``game``.

    :raises ValueError: a problem does not fit the game.
    """
    for problem in pack.problems:
        try:
            check(game, problem)
        except ValueError as error:
            raise ValueError(f"pack {pack.name!r}: {error}") from None


def packs_for(game: Game) -> dict[str, Pack]:
    """The packs that ``game`` ships for its rules as they are, by name.

    :raises ValueError: one of the game's pack files does not hold a pack.
    """
    packs = {name: load(path) for name, path in shipped(game).items()}
    return {name: pack for name, pack in packs.items() if is_for(game, pack)}
