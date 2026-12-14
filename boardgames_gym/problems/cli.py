"""``boardgames-problems``: see what packs there are, look into one, prove one, and make
packs of trials by design.

    boardgames-problems list [NAME]             the packs of every env, or of a game or an env
    boardgames-problems categories NAME [--words]
                                                a game's categories by stage, with the problems
                                                its packs have of each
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
from .categories import categories_of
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


def _categories(names: list[str], words: bool) -> int:
    """Print each game's categories by stage: for each, how many problems of the game's
    packs name it and in which pools, its title, and with ``words`` its sentences."""
    seen = set()
    for env_id in env_ids(*names):
        game = _game(env_id)
        listed = categories_of(game)
        if game.name in seen or not listed:
            continue
        seen.add(game.name)
        counts: Counter = Counter()
        pools: dict[str, Counter] = {}
        for pack in packs_for(game).values():
            for problem in pack.problems:
                named = problem.labels.get("category")
                counts[named] += 1
                if "pool" in problem.labels:
                    pools.setdefault(named, Counter())[problem.labels["pool"]] += 1
        print(f"{game.name}: {len(listed)} categories; {sum(counts.values()) - counts[None]} "
              f"problems of its packs have one")
        for stage in sorted({category.stage for category in listed}):
            print(f"stage {stage}")
            for category in listed:
                if category.stage != stage:
                    continue
                in_pools = ", ".join(f"{pool} {count}" for pool, count
                                     in sorted(pools.get(category.id, {}).items()))
                print(f"  {category.id:28} {counts[category.id]:6}  {category.title}"
                      + (f"  (in pools: {in_pools})" if in_pools else ""))
                for sentence in category.teaches if words else ():
                    print(f"      {sentence}")
    if not seen:
        print("no game named here lists categories")
    return 0


def _show(env_id: str, pack_name: str, problem_id: str | None) -> int:
    pack = find(_game(env_id), pack_name)
    if problem_id is not None:
        print(json.dumps(pack.problems[pack.index(problem_id)].record(), indent=2))
        return 0
    print(json.dumps({"name": pack.name, "sha256": pack.sha256, "problems": len(pack.problems),
                      **pack.header}, indent=2))
    for key in ("format", "labels.category", "labels.family", "labels.pool"):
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
            print(f"FAILED  {name}: {error}", flush=True)
        else:
            # A large pack takes minutes: each line is written when its pack is done.
            print(f"ok      {name}: {count} problems, each passed by its solution, failed by "
                  f"doing nothing and by a wrong answer", flush=True)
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
    sorting = commands.add_parser(
        "categories", help="a game's categories by stage, with the problems of each")
    sorting.add_argument("names", nargs="+", metavar="NAME", help="a game or an env id")
    sorting.add_argument("--words", action="store_true",
                         help="also print the sentences that teach each category")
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
        elif options.command == "categories":
            code = _categories(options.names, options.words)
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
