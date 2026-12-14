"""Trials by design: packs made from a bank of problems, in which what an experiment varies
differs from cell to cell, and what it does not vary does not.

A design is a TOML file::

    [design]
    env = "Chess-v0"          # the env the trials are for
    bank = "core"             # the pack they are taken from: one of the game's, or a file
    seed = 1                  # what every draw follows from
    per_cell = 12             # trials in each cell, in all the runs together
    runs = 2                  # packs the trials are dealt to
    longest_streak = 3        # at most so many trials of one cell in a row
    controls = 4              # locate trials a run, on positions the design leaves

    [filter]                  # what a problem needs to be taken at all
    moves = [1, 2]
    plays = { min = 2000 }

    [[factor]]                # what the experiment varies; the factors' levels are crossed
    name = "theme"
    levels = { fork = { themes = "fork" }, pin = { themes = "pin" } }

    [match]
    same = ["white"]                          # as many of each value in every cell
    close = { rating = 0.2, pieces = 0.2 }    # the cells' means, within so many deviations

    [exclude]
    packs = ["../ses-01/*.jsonl"]             # what the participant has had before

A condition names something a problem has (its ``format``, its ``answer``, or an entry of
its ``difficulty``, ``covariates`` or ``labels``) and says what it has to be: a value, a list
of values of which it is one, or a range ``{ min = 1, max = 2 }`` with both ends in. Where
the problem has a list (its themes), one of them has to fit.

:func:`read` reads a design, :func:`build` makes its packs, :func:`write` writes them with a
report of how the cells compare. The same design and the same bank give the same packs, on
every computer.
"""

from __future__ import annotations

import dataclasses
import glob
import hashlib
import importlib.metadata
import itertools
import json
import math
import tomllib
import zlib
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..core.rng import Draws, mix
from ..game import Game, envs, make_game
from .derive import as_control, as_judgement
from .files import find, load, save
from .model import POOLS, Candidate, Pack, Problem

#: What a problem has of its own that a condition may name, besides the entries of its
#: difficulty, covariates and labels.
OWN = ("format", "answer", "id", "base_id")
#: How many exchanges the search for close cells tries before it gives up.
EXCHANGES = 40_000
_TABLES = {"design", "filter", "factor", "match", "exclude"}
_KEYS = {"name", "env", "bank", "rules", "seed", "per_cell", "runs", "judge", "longest_streak",
         "controls"}


@dataclass(frozen=True)
class Factor:
    """Something an experiment varies.

    :ivar name: what it is called.
    :ivar levels: its levels by name, each the conditions a problem of that level meets.
    """

    name: str
    levels: Mapping[str, Mapping[str, Any]]


@dataclass(frozen=True)
class Design:
    """What a design file says, checked. See the module for what each part means.

    :ivar folder: where the paths of the design start from: its file's folder.
    :ivar sha256: the hash of its file, or of the table it was made from.
    """

    name: str
    env_id: str
    bank: str
    per_cell: int
    rules: Mapping[str, Any] = field(default_factory=dict)
    seed: int = 0
    runs: int = 1
    judge: str | None = None
    longest_streak: int | None = None
    controls: int = 0
    filter: Mapping[str, Any] = field(default_factory=dict)
    factors: tuple[Factor, ...] = ()
    same: tuple[str, ...] = ()
    close: Mapping[str, float] = field(default_factory=dict)
    exclude: tuple[str, ...] = ()
    folder: Path = Path(".")
    sha256: str = ""

    def cells(self) -> list[tuple[str, ...]]:
        """The cells: one level of each factor, the first factor's changing slowest. A
        design with no factor has one cell."""
        return list(itertools.product(*(factor.levels for factor in self.factors)))

    def game(self) -> Game:
        """The game the trials are for, with the env's rules and the design's own."""
        name, rules = envs()[self.env_id]
        return make_game(name, **{**rules, **self.rules})


@dataclass(frozen=True)
class Built:
    """What a design gives.

    :ivar packs: a pack a run, in order.
    :ivar counts: how many problems the bank has, fit the filter, were had before, are a
        position that came already in another form, fit a cell, and why the others fit none.
    :ivar balance: for each cell its candidates and, for each covariate matched, the mean
        and the deviation of its trials; ``spread`` has, for each covariate, the largest
        difference between two cells' means in deviations of the pool.
    """

    design: Design
    packs: tuple[Pack, ...]
    counts: Mapping[str, Any]
    balance: Mapping[str, Any]

    def report(self) -> str:
        """How the design was met, as Markdown: what was taken from where, and how the
        cells compare."""
        return _report(self)


# ---- reading a design ---------------------------------------------------------------------


def read(path: str | Path) -> Design:
    """The design that the TOML file at ``path`` holds, named after its file unless it says
    its name.

    :raises ValueError: the file is not there, is not TOML, or is no design.
    """
    path = Path(path)
    try:
        content = path.read_bytes()
        table = tomllib.loads(content.decode())
    except OSError as error:
        raise ValueError(f"design file {str(path)!r}: {error.strerror}") from None
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise ValueError(f"design file {str(path)!r}: {error}") from None
    return design_from(table, name=path.stem, folder=path.parent,
                       sha256=hashlib.sha256(content).hexdigest())


def design_from(table: Mapping[str, Any], name: str = "design", folder: str | Path = ".",
                sha256: str = "") -> Design:
    """The design that ``table`` describes, with the tables of a design file as its keys.

    :raises ValueError: a key is unknown, missing or wrong; the message names it.
    """
    def wrong(what: str) -> ValueError:
        return ValueError(f"design {name!r}: {what}")

    if not isinstance(table, Mapping) or set(table) - _TABLES:
        raise wrong(f"its tables are {sorted(_TABLES)}, not {sorted(set(table) - _TABLES)}")
    main = table.get("design", {})
    if set(main) - _KEYS:
        raise wrong(f"[design] has {sorted(_KEYS)}, not {sorted(set(main) - _KEYS)}")
    name = main.get("name", name)
    for key in ("env", "bank", "per_cell"):
        if key not in main:
            raise wrong(f"[design] needs {key}")
    if main["env"] not in envs():
        raise wrong(f"env {main['env']!r} is no registered env: {sorted(envs())}")
    if not isinstance(main["bank"], str) or not main["bank"]:
        raise wrong(f"bank {main['bank']!r}: a pack's name or a file's path")
    numbers = {"per_cell": (main["per_cell"], 1), "runs": (main.get("runs", 1), 1),
               "seed": (main.get("seed", 0), 0), "controls": (main.get("controls", 0), 0),
               "longest_streak": (main.get("longest_streak", 1), 1)}
    for key, (number, least) in numbers.items():
        if isinstance(number, bool) or not isinstance(number, int) or number < least:
            raise wrong(f"{key} {number!r}: a whole number from {least}")
    if main["per_cell"] % main.get("runs", 1):
        raise wrong(f"per_cell {main['per_cell']} is not a whole number of trials a run for "
                    f"{main['runs']} runs")
    rules = main.get("rules", {})
    if not isinstance(rules, Mapping):
        raise wrong("rules is a table of the game's rules")
    factors = []
    for entry in table.get("factor", []):
        if not isinstance(entry, Mapping) or set(entry) != {"name", "levels"}:
            raise wrong("a [[factor]] has a name and levels")
        levels = entry["levels"]
        if (not isinstance(entry["name"], str) or not entry["name"]
                or not isinstance(levels, Mapping) or len(levels) < 2):
            raise wrong(f"factor {entry['name']!r}: a name, and two levels or more")
        for level, conditions in levels.items():
            if "/" in level or not level.strip():
                raise wrong(f"factor {entry['name']!r}: level {level!r} is a word, with no /")
            _check_conditions(conditions, f"design {name!r}: level {level!r}")
        factors.append(Factor(entry["name"], {level: dict(conditions)
                                              for level, conditions in levels.items()}))
    if len({factor.name for factor in factors}) != len(factors):
        raise wrong("two factors have one name")
    _check_conditions(table.get("filter", {}), f"design {name!r}: [filter]")
    match = table.get("match", {})
    if not isinstance(match, Mapping) or set(match) - {"same", "close"}:
        raise wrong("[match] has same and close")
    same, close = match.get("same", []), match.get("close", {})
    if not isinstance(same, list) or not all(isinstance(one, str) for one in same):
        raise wrong("match.same is a list of names")
    if not isinstance(close, Mapping) or not all(
            isinstance(limit, (int, float)) and not isinstance(limit, bool) and limit > 0
            for limit in close.values()):
        raise wrong("match.close gives each name a number above 0: how far apart, in "
                    "standard deviations, the means of two cells may be")
    if (same or close) and not factors:
        raise wrong("[match] compares cells, and a design with no factor has one")
    exclude = table.get("exclude", {})
    packs = exclude.get("packs", []) if isinstance(exclude, Mapping) else None
    if packs is None or set(exclude) - {"packs"} or not isinstance(packs, list) or not all(
            isinstance(one, str) for one in packs):
        raise wrong("[exclude] has packs, a list of files or of patterns of files")
    design = Design(
        name=name, env_id=main["env"], bank=main["bank"], per_cell=main["per_cell"],
        rules=dict(rules), seed=main.get("seed", 0), runs=main.get("runs", 1),
        judge=main.get("judge"), longest_streak=main.get("longest_streak"),
        controls=main.get("controls", 0), filter=dict(table.get("filter", {})),
        factors=tuple(factors), same=tuple(same), close=dict(close), exclude=tuple(packs),
        folder=Path(folder),
        sha256=sha256 or hashlib.sha256(json.dumps(table, sort_keys=True, default=str)
                                        .encode()).hexdigest())
    try:
        game = design.game()
    except (TypeError, ValueError) as error:
        raise wrong(f"rules {dict(rules)}: {error}") from None
    if design.judge is not None and design.judge not in game.judgements:
        raise wrong(f"judge {design.judge!r} is no judgement of {game.name}'s: "
                    f"{sorted(game.judgements)}")
    return design


def _check_conditions(conditions: Any, where: str) -> None:
    """:raises ValueError: ``conditions`` is not a table of conditions."""
    def plain(value: Any) -> bool:
        return isinstance(value, (str, int, float, bool))

    if not isinstance(conditions, Mapping):
        raise ValueError(f"{where} is a table of conditions")
    for name, condition in conditions.items():
        if isinstance(condition, Mapping):
            fine = bool(condition) and set(condition) <= {"min", "max"} and all(
                isinstance(end, (int, float)) and not isinstance(end, bool)
                for end in condition.values())
        elif isinstance(condition, list):
            fine = bool(condition) and all(plain(one) for one in condition)
        else:
            fine = plain(condition)
        if not fine:
            raise ValueError(f"{where}: {name} = {condition!r} is not a value, a list of "
                             f"values, or a range with min, max or both")


# ---- what a problem has, and whether it fits ----------------------------------------------


def value(problem: Problem, name: str) -> Any:
    """What ``problem`` has under ``name``: one of :data:`OWN`, or an entry of its
    difficulty, its covariates or its labels; None when it has none.

    :raises ValueError: two of its difficulty, covariates and labels have the name.
    """
    if name in OWN:
        return getattr(problem, name)
    found = [table[name] for table in (problem.difficulty, problem.covariates, problem.labels)
             if name in table]
    if len(found) > 1:
        raise ValueError(f"problem {problem.id!r} has {name!r} in two of its difficulty, "
                         f"its covariates and its labels")
    return found[0] if found else None


def fits(problem: Problem, conditions: Mapping[str, Any]) -> bool:
    """Whether ``problem`` meets every one of ``conditions``."""
    for name, condition in conditions.items():
        has = value(problem, name)
        if has is None:
            return False
        if isinstance(condition, Mapping):
            if isinstance(has, bool) or not isinstance(has, (int, float)):
                return False
            if has < condition.get("min", has) or has > condition.get("max", has):
                return False
        else:
            wanted = condition if isinstance(condition, list) else [condition]
            if not any(one in wanted for one in (has if isinstance(has, (list, tuple))
                                                 else [has])):
                return False
    return True


def _number(problem: Problem, name: str) -> float:
    """:raises ValueError: ``problem`` has no number under ``name``."""
    has = value(problem, name)
    if isinstance(has, bool) or not isinstance(has, (int, float)):
        raise ValueError(f"problem {problem.id!r} has no number for {name!r} to be matched "
                         f"on: {has!r}")
    return float(has)


def _stratum(problem: Problem, same: Sequence[str]) -> str:
    """What ``problem`` has under each name of ``same``, as one text that sorts.

    :raises ValueError: it has nothing under one of them.
    """
    values = [value(problem, name) for name in same]
    if None in values:
        raise ValueError(f"problem {problem.id!r} has no {same[values.index(None)]!r} to be "
                         f"matched on")
    return json.dumps(values, sort_keys=True)


# ---- building -----------------------------------------------------------------------------


def build(design: Design) -> Built:
    """The packs of ``design``: its trials chosen from the bank, matched, dealt to the runs
    and put in order.

    :raises ValueError: the bank is not found, or the design cannot be met; the message says
        what is short, and where.
    """
    game = design.game()
    in_folder = design.folder / design.bank
    bank = find(game, in_folder if in_folder.is_file() else design.bank)
    fitting = [problem for problem in bank.problems if fits(problem, design.filter)]
    had, files = _had_before(design)
    fresh: list[Problem] = []
    taken: set[str] = set()
    before = 0
    for problem in fitting:
        if problem.base_id in had:
            before += 1
        elif problem.base_id not in taken:
            # A bank may hold one position in two forms: a participant sees it once.
            taken.add(problem.base_id)
            fresh.append(problem)
    if design.judge is not None:
        fresh = [as_judgement(game, problem, design.judge) for problem in fresh]
    cells = design.cells()
    candidates: dict[tuple[str, ...], list[Problem]] = {cell: [] for cell in cells}
    left_out: Counter[str] = Counter()
    for problem in fresh:
        cell = _cell(problem, design.factors)
        if isinstance(cell, str):
            left_out[cell] += 1
        else:
            candidates[cell].append(problem)
    counts = {"bank": len(bank.problems), "fit the filter": len(fitting),
              "had before": before, "files of before": len(files),
              "the same position again": len(fitting) - before - len(fresh),
              "fit a cell": sum(map(len, candidates.values())), "left out": dict(left_out)}
    if any(problem.labels.get("pool") == POOLS[-1] for problem in bank.problems):
        # The bank keeps a pool for trials: how much of what the design takes is not of it.
        counts["of other pools"] = sum(problem.labels.get("pool") != POOLS[-1]
                                       for problem in fitting)
    chosen, spare, quotas = _choose(design, candidates)
    spread = _bring_close(design, candidates, chosen, spare)
    balance = {
        "cells": {"/".join(cell) or "all": {
            "candidates": len(candidates[cell]), "chosen": len(chosen[cell]),
            **{name: _mean_and_deviation([_number(problem, name) for problem in chosen[cell]])
               for name in design.close}} for cell in cells},
        "spread": spread, "same": quotas}
    packs = _packs(design, game, bank, cells, chosen, spare)
    return Built(design, packs, counts, balance)


def _had_before(design: Design) -> tuple[set[str], list[str]]:
    """The base ids of the problems in the packs that the design leaves out, and the files
    they were read from.

    :raises ValueError: a file that fits a pattern is no pack.
    """
    had: set[str] = set()
    files: list[str] = []
    for pattern in design.exclude:
        for path in sorted(glob.glob(str(design.folder / pattern), recursive=True)):
            if Path(path).is_file():
                files.append(path)
                had.update(problem.base_id for problem in load(path).problems)
    return had, files


def _cell(problem: Problem, factors: Sequence[Factor]) -> tuple[str, ...] | str:
    """The cell ``problem`` is of: the level of each factor that it fits; or, in words, why
    it is of none."""
    levels = []
    for factor in factors:
        fitting = [level for level, conditions in factor.levels.items()
                   if fits(problem, conditions)]
        if len(fitting) != 1:
            return f"{'several levels' if fitting else 'no level'} of {factor.name}"
        levels.append(fitting[0])
    return tuple(levels)


def _draws(design: Design, *what: str) -> Draws:
    """The draws for one thing a design decides, by its name: the same whatever else is
    drawn."""
    return Draws(mix(design.seed, *(zlib.crc32(one.encode()) for one in what)))


def _choose(design: Design, candidates: Mapping[tuple[str, ...], list[Problem]]) -> tuple[
        dict[tuple[str, ...], list[Problem]], dict[tuple[str, ...], dict[str, list[Problem]]],
        dict[str, int]]:
    """For each cell the trials taken first and the ones left, by stratum; and how many
    trials each stratum gives a cell. A stratum is one value of everything in ``same``, and
    each gives every cell as many trials: in proportion to what the scarcest cell has of it.

    :raises ValueError: a cell has too few candidates, or the cells share too few strata.
    """
    have = {"/".join(cell) or "all": len(found) for cell, found in candidates.items()}
    if min(have.values()) < design.per_cell:
        raise ValueError(f"design {design.name!r}: per_cell is {design.per_cell}, and a cell "
                         f"has fewer problems that fit: {have}")
    by_stratum: dict[tuple[str, ...], dict[str, list[Problem]]] = {}
    for cell, found in candidates.items():
        groups: dict[str, list[Problem]] = {}
        for problem in found:
            groups.setdefault(_stratum(problem, design.same), []).append(problem)
        by_stratum[cell] = {stratum: _draws(design, "choose", "/".join(cell), stratum)
                            .shuffled(group) for stratum, group in sorted(groups.items())}
    strata = sorted(set().union(*by_stratum.values()))
    most = {stratum: min(len(groups.get(stratum, ())) for groups in by_stratum.values())
            for stratum in strata}
    total = sum(most.values())
    if total < design.per_cell:
        raise ValueError(
            f"design {design.name!r}: with the same {list(design.same)} in every cell, a "
            f"cell gets {total} trials at most, and per_cell is {design.per_cell}: of "
            f"{len(strata)} combinations of values, the cells share too few. Match fewer "
            f"things in match.same, or put the numbers among them in match.close.")
    # In proportion, the whole numbers first and what is left to the largest remainders.
    quotas = {stratum: design.per_cell * most[stratum] // total for stratum in strata}
    by_remainder = sorted(strata, key=lambda stratum: -(design.per_cell * most[stratum] % total))
    for stratum in by_remainder[:design.per_cell - sum(quotas.values())]:
        quotas[stratum] += 1
    chosen = {cell: [problem for stratum in strata
                     for problem in groups.get(stratum, [])[:quotas[stratum]]]
              for cell, groups in by_stratum.items()}
    spare = {cell: {stratum: groups.get(stratum, [])[quotas[stratum]:] for stratum in strata}
             for cell, groups in by_stratum.items()}
    return chosen, spare, {stratum: count for stratum, count in quotas.items() if count}


def _mean_and_deviation(numbers: Sequence[float]) -> tuple[float, float]:
    mean = sum(numbers) / len(numbers)
    return mean, math.sqrt(sum((number - mean) ** 2 for number in numbers) / len(numbers))


def _bring_close(design: Design, candidates: Mapping[tuple[str, ...], list[Problem]],
                 chosen: dict[tuple[str, ...], list[Problem]],
                 spare: dict[tuple[str, ...], dict[str, list[Problem]]]) -> dict[str, float]:
    """Exchange trials for ones left, in the same cell and stratum, until for each covariate
    of ``close`` the largest difference between two cells' means is within its limit, in
    standard deviations of all the candidates. Return those differences.

    :raises ValueError: the limits are not reached; the message says how near it came.
    """
    names = list(design.close)
    cells = list(chosen)
    if not names:
        return {}
    pool = [problem for found in candidates.values() for problem in found]
    numbers = {problem.id: [_number(problem, name) for name in names] for problem in pool}
    deviations = [_mean_and_deviation([numbers[problem.id][place] for problem in pool])[1]
                  for place in range(len(names))]
    limits = [design.close[name] for name in names]
    sums = {cell: [sum(numbers[problem.id][place] for problem in chosen[cell])
                   for place in range(len(names))] for cell in cells}
    strata = {problem.id: _stratum(problem, design.same) for problem in pool}

    def spreads() -> list[float]:
        found = []
        for place in range(len(names)):
            means = [sums[cell][place] / design.per_cell for cell in cells]
            apart = max(means) - min(means)
            found.append(apart / deviations[place] if deviations[place] else 0.0)
        return found

    def too_far(found: list[float]) -> float:
        return sum(max(0.0, apart - limit) ** 2 for apart, limit in zip(found, limits))

    draws = _draws(design, "exchange")
    now = spreads()
    for _ in range(EXCHANGES):
        if too_far(now) <= 0.0:
            break
        # In one of the two cells that are furthest apart on the covariate that is worst.
        worst = max(range(len(names)), key=lambda place: now[place] - limits[place])
        by_mean = sorted(cells, key=lambda cell: sums[cell][worst])
        cell = (by_mean[0], by_mean[-1])[draws.below(2)]
        place = draws.below(design.per_cell)
        out = chosen[cell][place]
        left = spare[cell][strata[out.id]]
        if not left:
            continue
        other = draws.below(len(left))
        before = list(sums[cell])
        sums[cell] = [total + new - old for total, new, old in zip(
            before, numbers[left[other].id], numbers[out.id])]
        after = spreads()
        if too_far(after) < too_far(now) - 1e-12:
            chosen[cell][place], left[other] = left[other], out
            now = after
        else:
            sums[cell] = before
    if too_far(now) > 0.0:
        means = {name: {"/".join(cell): round(sums[cell][place] / design.per_cell, 2)
                        for cell in cells} for place, name in enumerate(names)}
        raise ValueError(
            f"design {design.name!r}: the cells do not come close enough. "
            + "; ".join(f"{name}: {apart:.2f} deviations between two cells, {limit} allowed, "
                        f"means {means[name]}"
                        for name, apart, limit in zip(names, now, limits) if apart > limit)
            + ". Allow more in match.close, ask for fewer trials a cell, or filter less.")
    return {name: apart for name, apart in zip(names, now)}


def _packs(design: Design, game: Game, bank: Pack, cells: Sequence[tuple[str, ...]],
           chosen: Mapping[tuple[str, ...], list[Problem]],
           spare: Mapping[tuple[str, ...], dict[str, list[Problem]]]) -> tuple[Pack, ...]:
    """A pack a run: each cell's trials dealt to the runs, the controls added, the order
    drawn."""
    names = ["/".join(cell) or "all" for cell in cells]
    dealt: list[dict[str, list[Problem]]] = [{name: [] for name in names}
                                             for _ in range(design.runs)]
    for index, (cell, name) in enumerate(zip(cells, names)):
        levels = {factor.name: level for factor, level in zip(design.factors, cell)}
        strata = {problem.id: _stratum(problem, design.same) for problem in chosen[cell]}
        # A stratum's trials go to the runs in turn, so each run has its share of each.
        in_order = sorted(chosen[cell], key=lambda problem: strata[problem.id])
        for place, problem in enumerate(in_order):
            dealt[(place + index) % design.runs][name].append(dataclasses.replace(
                problem, labels={**problem.labels, "cell": name, "levels": levels}))
    for run, by_cell in enumerate(dealt):
        for index, (name, trials) in enumerate(by_cell.items()):
            # In a run, each button is the right one as often as the others in every cell.
            by_cell[name] = [_on_button(design, problem, place + run + index)
                             if problem.format == "choice" else problem
                             for place, problem in enumerate(trials)]
    if design.controls:
        squares = [cell.id for cell in game.board().cells]
        # Positions of every cell in turn, and of any stratum.
        left = _in_turn([_draws(design, "controls", name).shuffled(
            [problem for group in spare[cell].values() for problem in group])
            for cell, name in zip(cells, names)])
        wanted = design.controls * design.runs
        if len(left) < wanted:
            raise ValueError(f"design {design.name!r}: {wanted} controls, and {len(left)} "
                             f"problems are left once the trials are taken")
        for place, problem in enumerate(left[:wanted]):
            control = as_control(problem, _draws(design, "target", problem.id).choice(squares))
            dealt[place % design.runs].setdefault("control", []).append(
                dataclasses.replace(control, labels={"cell": "control"}))
    made = []
    for run, by_cell in enumerate(dealt, 1):
        order = _order(design, {name: len(trials) for name, trials in by_cell.items()}, run)
        waiting = {name: _draws(design, "within", str(run), name).shuffled(trials)
                   for name, trials in by_cell.items()}
        problems = [waiting[name].pop() for name in order]
        header = {key: bank.header[key] for key in ("game", "rules", "licence", "author",
                                                    "source") if key in bank.header}
        header.update({
            "title": f"{design.name}: run {run} of {design.runs}",
            "design": {"name": design.name, "sha256": design.sha256, "seed": design.seed,
                       "bank": bank.name, "bank_sha256": bank.sha256, "run": run,
                       "runs": design.runs, "cells": [name for name in by_cell],
                       "made_with": "boardgames-gym "
                                    + importlib.metadata.version("boardgames-gym")}})
        made.append(Pack(f"{design.name}-run-{run}", tuple(problems), header))
    return tuple(made)


def _on_button(design: Design, problem: Problem, place: int) -> Problem:
    """A choice with its right move on the option button that ``place`` calls for, so that
    in a cell each button is right as often as the others; the other moves in a drawn
    order."""
    right = next(candidate for candidate in problem.candidates if candidate.correct)
    others = _draws(design, "buttons", problem.id).shuffled(
        [candidate for candidate in problem.candidates if not candidate.correct])
    button = place % len(problem.candidates)
    return dataclasses.replace(problem, candidates=(*others[:button], Candidate(
        right.move, True), *others[button:]))


def _in_turn(lists: Sequence[Sequence[Problem]]) -> list[Problem]:
    """The problems of several lists, one of each in turn, until all are through."""
    longest = max(map(len, lists), default=0)
    return [one[place] for place in range(longest) for one in lists if place < len(one)]


def _order(design: Design, counts: Mapping[str, int], run: int) -> list[str]:
    """The cells of a run's trials in a drawn order, with no more than ``longest_streak`` of
    one cell in a row.

    :raises ValueError: no such order is found.
    """
    longest = design.longest_streak
    draws = _draws(design, "order", str(run))
    for _ in range(500):
        left, order = dict(counts), []
        while len(order) < sum(counts.values()):
            streak = len(order) - next((place for place in range(len(order) - 1, -1, -1)
                                        if order[place] != order[-1]), -1) - 1
            allowed = [name for name, count in left.items() if count and not (
                longest is not None and order and name == order[-1] and streak >= longest)]
            if not allowed:
                break
            # The more a cell has left, the likelier it comes next: none is left for the end.
            name = allowed[draws.weighted([left[name] for name in allowed])]
            order.append(name)
            left[name] -= 1
        else:
            return order
    raise ValueError(f"design {design.name!r}: no order of {dict(counts)} trials has "
                     f"{longest} of one cell in a row at most")


# ---- writing ------------------------------------------------------------------------------


def write(built: Built, folder: str | Path) -> list[Path]:
    """Write the packs of ``built`` to ``folder``, a ``.jsonl`` file a run, and its report
    beside them; return the files."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for pack in built.packs:
        written.append(folder / f"{pack.name}.jsonl")
        save(written[-1], pack.problems, pack.header)
    written.append(folder / f"{built.design.name}.md")
    written[-1].write_text(built.report(), encoding="utf-8", newline="\n")
    return written


def _report(built: Built) -> str:
    design, counts, balance = built.design, built.counts, built.balance
    trials = sum(len(pack.problems) for pack in built.packs)
    lines = [
        f"# {design.name}", "",
        f"{len(built.packs)} run{'s' if len(built.packs) > 1 else ''} of "
        f"{trials // len(built.packs)} trials for `{design.env_id}`: {len(balance['cells'])} "
        f"cell{'s' if len(balance['cells']) > 1 else ''} of {design.per_cell} trials"
        + (f", and {design.controls} controls a run" if design.controls else "") + ".", "",
        f"- design `{design.sha256[:12]}`, seed {design.seed}",
        f"- bank `{design.bank}` (`{built.packs[0].header['design']['bank_sha256'][:12]}`): "
        f"{counts['bank']} problems, {counts['fit the filter']} fit the filter",
        f"- had before: {counts['had before']}, in {counts['files of before']} "
        f"file{'' if counts['files of before'] == 1 else 's'}"
        + (f"; the same position in another form: {counts['the same position again']}"
           if counts["the same position again"] else ""),
        f"- fit a cell: {counts['fit a cell']}"
        + "".join(f"; {count} fit {why}" for why, count in sorted(counts["left out"].items())),
        *([f"- the bank keeps a pool for trials, and {counts['of other pools']} of the "
           f"problems that fit the filter are of another pool, which a course or practice "
           f"may have shown: add `pool = \"{POOLS[-1]}\"` to `[filter]`"]
          if counts.get("of other pools") else []),
        "", "## Cells", "",
        "| cell | candidates | trials |" + "".join(f" {name} |" for name in design.close),
        "|---|---|---|" + "---|" * len(design.close)]
    for name, cell in balance["cells"].items():
        lines.append(f"| {name} | {cell['candidates']} | {cell['chosen']} |" + "".join(
            f" {cell[covariate][0]:.2f} ± {cell[covariate][1]:.2f} |"
            for covariate in design.close))
    if design.close:
        lines += ["", "Mean ± standard deviation of each cell's trials. The largest difference "
                  "between two cells' means, in standard deviations of all the candidates:", ""]
        lines += [f"- {name}: {apart:.2f} ({design.close[name]} allowed)"
                  for name, apart in balance["spread"].items()]
    if design.same:
        lines += ["", f"The same in every cell ({', '.join(design.same)}):", ""]
        for stratum, count in balance["same"].items():
            values = zip(design.same, json.loads(stratum))
            lines.append(f"- {', '.join(f'{name} {one!r}' for name, one in values)}: "
                         f"{count} trials")
    lines += ["", "## Runs", "", "| run | pack | trials | cells in order |", "|---|---|---|---|"]
    for pack in built.packs:
        order = " ".join(problem.labels["cell"] for problem in pack.problems)
        lines.append(f"| {pack.header['design']['run']} | `{pack.name}` | "
                     f"{len(pack.problems)} | {order} |")
    return "\n".join(lines) + "\n"
