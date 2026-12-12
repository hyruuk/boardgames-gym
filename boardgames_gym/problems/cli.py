"""``boardgames-problems``: see what packs there are, look into one, prove one, and make
packs of trials by design.

    boardgames-problems list [NAME]             the packs of every env, or of a game or an env
    boardgames-problems show ENV_ID PACK [ID]   a pack's header and counts, or one problem
    boardgames-problems check ENV_ID [PACK...]  play every problem: its solution passes it,
                                                doing nothing fails it, a wrong answer fails it
    boardgames-problems design FILE [--out FOLDER] [--seed N] [--exclude PATTERN ...]
                                                the packs of a design, and how its cells compare

PACK is one of the game's own packs by name, or a pack file by its path.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections import Counter
from pathlib import Path

from ..game import envs, make_game
from ..testing.conformance import env_ids, prove
from . import design as designs
from .files import find, packs_for


def _game(env_id: str):
    name, rules = envs()[env_id]
    return make_game(name, **rules)


def _list(names: list[str]) -> int:
    for env_id in env_ids(*names):
        packs = packs_for(_game(env_id))
        print(f"{env_id}: {len(packs)} pack{'' if len(packs) == 1 else 's'}")
        for name, pack in packs.items():
            formats = Counter(problem.format for problem in pack.problems)
            counts = ", ".join(f"{count} {form}" for form, count in sorted(formats.items()))
            print(f"  {name:22} {len(pack.problems):6}  ({counts})  {pack.header.get('title', '')}")
    return 0


def _show(env_id: str, pack_name: str, problem_id: str | None) -> int:
    pack = find(_game(env_id), pack_name)
    if problem_id is not None:
        print(json.dumps(pack.problems[pack.index(problem_id)].record(), indent=2))
        return 0
    print(json.dumps({"name": pack.name, "sha256": pack.sha256, "problems": len(pack.problems),
                      **pack.header}, indent=2))
    for key in ("format", "labels.theme", "labels.family"):
        field, _, inner = key.partition(".")
        counted = Counter(str(getattr(problem, field).get(inner)) if inner
                          else problem.format for problem in pack.problems)
        if set(counted) != {"None"}:
            print(f"{key}: " + ", ".join(f"{count} {value}"
                                         for value, count in sorted(counted.items())))
    print("first ids: " + " ".join(problem.id for problem in pack.problems[:8]))
    return 0


def _check(env_id: str, pack_names: list[str]) -> int:
    game = _game(env_id)
    failed = 0
    for name in pack_names or list(packs_for(game)):
        try:
            count = prove(env_id, name, every=True)
        except (AssertionError, ValueError) as error:
            failed += 1
            print(f"FAILED  {name}: {error}")
        else:
            print(f"ok      {name}: {count} problems, each passed by its solution, failed by "
                  f"doing nothing and by a wrong answer")
    return 1 if failed else 0


def _design(file: str, out: str | None, seed: int | None, exclude: list[str]) -> int:
    design = designs.read(file)
    # A pattern given on the command line starts from where the command is run.
    design = dataclasses.replace(
        design, seed=design.seed if seed is None else seed,
        exclude=(*design.exclude, *(str(Path(pattern).absolute()) for pattern in exclude)))
    built = designs.build(design)
    print(built.report())
    if out is None:
        print("Nothing is written: give --out FOLDER for the packs and this report.")
    else:
        for path in designs.write(built, out):
            print(f"written: {path}")
    return 0


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="boardgames-problems",
        description="See what packs of problems there are, look into one, prove one, and "
                    "make packs of trials by design.")
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list", help="the packs of every env, or of a game or an env")
    listing.add_argument("names", nargs="*", metavar="NAME")
    showing = commands.add_parser("show", help="a pack's header and counts, or one problem")
    showing.add_argument("env_id")
    showing.add_argument("pack")
    showing.add_argument("problem", nargs="?", metavar="ID")
    checking = commands.add_parser("check", help="play every problem of a pack, three ways")
    checking.add_argument("env_id")
    checking.add_argument("packs", nargs="*", metavar="PACK")
    designing = commands.add_parser(
        "design", help="the packs of a design, and how its cells compare")
    designing.add_argument("file", help="the design, a TOML file")
    designing.add_argument("--out", metavar="FOLDER",
                           help="where the packs and the report are written; without it "
                                "the report is only shown")
    designing.add_argument("--seed", type=int, help="draw from this seed, not the design's")
    designing.add_argument("--exclude", nargs="+", default=[], metavar="PATTERN",
                           help="packs whose problems are left out, besides the design's own")
    options = parser.parse_args(arguments)
    try:
        if options.command == "list":
            code = _list(options.names)
        elif options.command == "show":
            code = _show(options.env_id, options.pack, options.problem)
        elif options.command == "design":
            code = _design(options.file, options.out, options.seed, options.exclude)
        else:
            code = _check(options.env_id, options.packs)
    except (ValueError, KeyError) as error:
        sys.exit(f"boardgames-problems: {error}")
    sys.exit(code)


if __name__ == "__main__":
    main()
