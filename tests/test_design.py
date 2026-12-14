"""Trials by design: what a design may say, which problems fit it, cells that are alike in
what is matched, what a participant has had left out, runs in order, and the same packs each
time."""

import hashlib
import itertools
from collections import Counter
from pathlib import Path

import pytest

from boardgames_gym.game import make_game
from boardgames_gym.problems import design
from boardgames_gym.problems.cli import main
from boardgames_gym.problems.files import load, save
from boardgames_gym.problems.model import Problem
from boardgames_gym.testing.conformance import prove

DOCS = Path(__file__).parent.parent / "docs" / "designs"


def bank(folder, count: int = 240):
    """A bank of ``locate`` problems of a toy game with made-up numbers: ``group`` a or b,
    ``side`` 0 or 1 (three in four of a's are 0, one in four of b's), ``size`` larger in a
    than in b on average, ``kinds`` a list."""
    problems = []
    for number in range(count):
        group = "a" if number % 2 == 0 else "b"
        side = int(number % 8 >= 6) if group == "a" else int(number % 8 >= 2)
        size = number % 10 + (6 if group == "a" else 0)
        problems.append(Problem(
            f"p{number:03d}", "-,-,- X", format="locate", target="b2",
            difficulty={"rating": 1000 + 5 * number},
            covariates={"side": side, "size": size},
            labels={"group": group, "kinds": ["even" if number % 4 < 2 else "odd", group]}))
    path = folder / "bank.jsonl"
    save(path, problems, {"title": "made up", "game": "toydrop", "licence": "CC0-1.0",
                          "rules": {"cols": 3, "rows": 3}})
    return path


def table(**changes) -> dict:
    """A design on the made-up bank, with ``changes`` laid over its tables."""
    made = {"design": {"env": "ToyDrop-v0", "bank": "bank.jsonl", "seed": 1, "per_cell": 12,
                       "runs": 2},
            "factor": [{"name": "group", "levels": {"a": {"group": "a"}, "b": {"group": "b"}}}]}
    for key, change in changes.items():
        made[key] = {**made.get(key, {}), **change} if isinstance(change, dict) else change
    return made


def built(folder, **changes) -> design.Built:
    return design.build(design.design_from(table(**changes), name="made", folder=folder))


def trials(result: design.Built) -> list[Problem]:
    return [problem for pack in result.packs for problem in pack.problems]


# ---- what a design may say ----------------------------------------------------------------


def test_a_design_file_is_read_with_its_name_its_folder_and_its_hash():
    read = design.read(DOCS / "chess-fork-pin.toml")
    assert (read.name, read.env_id, read.bank, read.per_cell, read.runs) == (
        "chess-fork-pin", "Chess-v0", "core", 12, 2)
    assert read.folder == DOCS and len(read.sha256) == 64
    assert read.cells() == [("fork", "easy"), ("fork", "hard"), ("pin", "easy"), ("pin", "hard")]
    assert read.same == ("white",) and read.close == {"pieces": 0.2, "legal": 0.2}
    assert design.design_from({"design": {"env": "Go-v0", "bank": "core-9x9",
                                          "per_cell": 3}}).cells() == [()]


@pytest.mark.parametrize("changes, message", [
    ({"design": {"bank": 3}}, "bank 3"),
    ({"design": {"env": "Checkers-v9"}}, "env 'Checkers-v9' is no registered env"),
    ({"design": {"per_cell": 0}}, "per_cell 0: a whole number from 1"),
    ({"design": {"per_cell": 7}}, "7 is not a whole number of trials a run for 2 runs"),
    ({"design": {"runs": 2.5}}, "runs 2.5"),
    ({"design": {"seed": -1}}, "seed -1"),
    ({"design": {"longest_streak": 0}}, "longest_streak 0"),
    ({"design": {"controls": True}}, "controls True"),
    ({"design": {"trials": 4}}, r"\[design\] has .* not \['trials'\]"),
    ({"design": {"judge": "mate_in_1"}}, "judge 'mate_in_1' is no judgement of toydrop's"),
    ({"design": {"rules": {"rows": 0}}}, "rules {'rows': 0}"),
    ({"filters": {}}, r"its tables are .* not \['filters'\]"),
    ({"filter": {"size": {"between": 3}}}, r"\[filter\]: size = {'between': 3} is not a value"),
    ({"filter": {"size": []}}, "size = \\[\\] is not a value"),
    ({"factor": [{"name": "group", "levels": {"a": {"group": "a"}}}]}, "two levels or more"),
    ({"factor": [{"name": "group", "levels": {"a/b": {}, "c": {}}}]}, "is a word, with no /"),
    ({"factor": [{"name": "g", "levels": {"a": {}, "b": {}}}] * 2}, "two factors have one name"),
    ({"factor": [{"name": "g", "levels": {"a": {"size": [[1]]}, "b": {}}}]}, "level 'a'"),
    ({"factor": [], "match": {"same": ["side"]}}, "a design with no factor has one"),
    ({"match": {"close": {"size": 0}}}, "a number above 0"),
    ({"match": {"alike": ["side"]}}, r"\[match\] has same and close"),
    ({"exclude": {"packs": "old.jsonl"}}, r"\[exclude\] has packs, a list"),
])
def test_a_design_that_is_wrong_is_refused_with_what_is_wrong(changes, message):
    with pytest.raises(ValueError, match=message):
        design.design_from(table(**changes), name="made")


def test_a_design_needs_its_env_its_bank_and_its_trials_a_cell(tmp_path):
    for key in ("env", "bank", "per_cell"):
        without = table()
        del without["design"][key]
        with pytest.raises(ValueError, match=rf"\[design\] needs {key}"):
            design.design_from(without)
    with pytest.raises(ValueError, match="No such file"):
        design.read(tmp_path / "missing.toml")
    (tmp_path / "broken.toml").write_text("[design\n")
    with pytest.raises(ValueError, match="broken.toml"):
        design.read(tmp_path / "broken.toml")


# ---- what fits ----------------------------------------------------------------------------


def test_a_condition_is_a_value_one_of_several_or_a_range_and_a_list_fits_by_one_item():
    problem = Problem("x", "-,-,- X", format="judge", question="?", answer=True,
                      difficulty={"rating": 1200}, covariates={"side": 1},
                      labels={"kinds": ["fork", "short"], "theme": "fork"})
    for conditions, fit in (
            ({"side": 1}, True), ({"side": 0}, False), ({"side": [0, 1]}, True),
            ({"rating": {"min": 1200, "max": 1200}}, True), ({"rating": {"min": 1201}}, False),
            ({"rating": {"max": 1199}}, False), ({"rating": {"max": 2000}}, True),
            ({"kinds": "short"}, True), ({"kinds": ["pin", "fork"]}, True),
            ({"kinds": "pin"}, False), ({"theme": {"min": 1}}, False),
            ({"format": "judge", "answer": True}, True), ({"answer": False}, False),
            ({"nothing": 1}, False), ({"side": 1, "rating": {"min": 2000}}, False), ({}, True)):
        assert design.fits(problem, conditions) is fit, conditions
    assert design.value(problem, "base_id") == "x" and design.value(problem, "nothing") is None
    twice = Problem("y", "-,-,- X", format="locate", target="a1",
                    covariates={"side": 1}, labels={"side": "left"})
    with pytest.raises(ValueError, match="has 'side' in two of"):
        design.value(twice, "side")


# ---- building -----------------------------------------------------------------------------


def test_each_run_has_its_share_of_each_cell_and_no_problem_comes_twice(tmp_path):
    bank(tmp_path)
    result = built(tmp_path, design={"per_cell": 20, "runs": 4})
    assert [pack.name for pack in result.packs] == [f"made-run-{run}" for run in (1, 2, 3, 4)]
    for run, pack in enumerate(result.packs, 1):
        assert Counter(problem.labels["cell"] for problem in pack.problems) == {"a": 5, "b": 5}
        assert pack.header["design"]["run"] == run and pack.header["design"]["runs"] == 4
        assert pack.header["game"] == "toydrop" and pack.header["licence"] == "CC0-1.0"
        assert pack.header["design"]["bank_sha256"] == load(tmp_path / "bank.jsonl").sha256
        assert pack.header["title"] == f"made: run {run} of 4"
    every = trials(result)
    assert len({problem.base_id for problem in every}) == len(every) == 40
    for problem in every:
        assert problem.labels["levels"] == {"group": problem.labels["cell"]}
        assert problem.labels["group"] == problem.labels["cell"]      # what it had is kept
    assert result.counts == {"bank": 240, "fit the filter": 240, "had before": 0,
                             "files of before": 0, "the same position again": 0,
                             "fit a cell": 240, "left out": {}}


def test_the_same_design_gives_the_same_packs_and_another_seed_gives_others(tmp_path):
    bank(tmp_path)
    first, again = built(tmp_path), built(tmp_path)
    assert [pack.sha256 for pack in first.packs] == [pack.sha256 for pack in again.packs]
    other = built(tmp_path, design={"seed": 2})
    assert {problem.id for problem in trials(other)} != {problem.id for problem in trials(first)}


def test_the_filter_and_the_levels_say_which_problems_are_candidates(tmp_path):
    bank(tmp_path)
    result = built(tmp_path, filter={"rating": {"min": 1500}, "kinds": "even"},
                   factor=[{"name": "side", "levels": {"zero": {"side": 0}, "one": {"side": 1}}},
                           {"name": "size", "levels": {"small": {"size": {"max": 5}},
                                                       "middle": {"size": [5, 6, 7, 8]}}}],
                   design={"per_cell": 2})
    assert list(result.balance["cells"]) == ["zero/small", "zero/middle", "one/small",
                                             "one/middle"]
    for problem in trials(result):
        assert problem.difficulty["rating"] >= 1500 and "even" in problem.labels["kinds"]
        side, size = problem.labels["cell"].split("/")
        assert problem.covariates["side"] == (side == "one")
        assert (problem.covariates["size"] < 5) == (size == "small")      # 5 fits two levels
    assert result.counts["fit the filter"] == 70
    assert set(result.counts["left out"]) == {"no level of size", "several levels of size"}
    assert result.counts["fit a cell"] + sum(result.counts["left out"].values()) == 70


def test_same_gives_every_cell_as_many_of_each_value(tmp_path):
    bank(tmp_path)
    result = built(tmp_path, match={"same": ["side"]}, design={"per_cell": 20, "runs": 2})
    for cell in ("a", "b"):
        sides = Counter(problem.covariates["side"] for problem in trials(result)
                        if problem.labels["cell"] == cell)
        assert sides == {0: 10, 1: 10}                   # a has 30 of side 1, b 30 of side 0
    assert result.balance["same"] == {"[0]": 10, "[1]": 10}
    for pack in result.packs:                            # and each run has its share
        assert Counter((problem.labels["cell"], problem.covariates["side"])
                       for problem in pack.problems) == {("a", 0): 5, ("a", 1): 5,
                                                         ("b", 0): 5, ("b", 1): 5}
    with pytest.raises(ValueError, match="a cell gets 60 trials at most, and per_cell is 62"):
        built(tmp_path, match={"same": ["side"]}, design={"per_cell": 62})
    with pytest.raises(ValueError, match="has no 'weight' to be matched on"):
        built(tmp_path, match={"same": ["weight"]})


def test_close_brings_the_cells_means_within_the_limit(tmp_path):
    bank(tmp_path)
    free = built(tmp_path, design={"per_cell": 20})
    means = {cell: sum(problem.covariates["size"] for problem in trials(free)
                       if problem.labels["cell"] == cell) / 20 for cell in ("a", "b")}
    assert means["a"] - means["b"] > 3                   # a's sizes are 6 more on average
    close = built(tmp_path, design={"per_cell": 20}, match={"close": {"size": 0.1}})
    spread = close.balance["spread"]["size"]
    assert 0 <= spread <= 0.1
    cells = close.balance["cells"]
    numbers = [problem.covariates["size"] for problem in load(tmp_path / "bank.jsonl").problems]
    mean = sum(numbers) / len(numbers)
    deviation = (sum((number - mean) ** 2 for number in numbers) / len(numbers)) ** 0.5
    assert abs(cells["a"]["size"][0] - cells["b"]["size"][0]) / deviation == pytest.approx(spread)
    assert cells["a"]["candidates"] == 120 and cells["a"]["chosen"] == 20
    both = built(tmp_path, design={"per_cell": 20},
                 match={"same": ["side"], "close": {"size": 0.1, "rating": 0.1}})
    assert max(both.balance["spread"].values()) <= 0.1
    for cell in ("a", "b"):                              # and what is the same stays the same
        assert Counter(problem.covariates["side"] for problem in trials(both)
                       if problem.labels["cell"] == cell) == {0: 10, 1: 10}


def test_cells_that_cannot_be_close_are_said_with_how_near_they_came(tmp_path):
    bank(tmp_path)
    levels = {"small": {"size": {"max": 4}}, "large": {"size": {"min": 9}}}
    with pytest.raises(ValueError, match=r"size: \d\.\d\d deviations between two cells, 0.1 "
                                         r"allowed, means {'small': .*'large': .*Allow more"):
        built(tmp_path, factor=[{"name": "size", "levels": levels}],
              match={"close": {"size": 0.1}})
    with pytest.raises(ValueError, match="has no number for 'kinds'"):
        built(tmp_path, match={"close": {"kinds": 0.5}})
    with pytest.raises(ValueError, match=r"fewer problems that fit: {'a': 120, 'b': 120}"):
        built(tmp_path, design={"per_cell": 122})


def test_what_a_participant_has_had_is_left_out(tmp_path):
    bank(tmp_path)
    first = built(tmp_path, design={"per_cell": 40})
    design.write(first, tmp_path / "ses-01")
    second = built(tmp_path, design={"per_cell": 40}, exclude={"packs": ["ses-*/*.jsonl"]})
    assert second.counts["had before"] == 80 and second.counts["files of before"] == 2
    had = {problem.base_id for problem in trials(first)}
    assert not had & {problem.base_id for problem in trials(second)}
    design.write(second, tmp_path / "ses-02")
    with pytest.raises(ValueError, match=r"fewer problems that fit: {'a': 40, 'b': 40}"):
        built(tmp_path, design={"per_cell": 42}, exclude={"packs": ["ses-*/*.jsonl"]})
    nothing = built(tmp_path, exclude={"packs": ["no-such-folder/*.jsonl"]})
    assert nothing.counts["files of before"] == 0


def test_a_position_that_the_bank_holds_in_two_forms_comes_once(tmp_path):
    whole = load(bank(tmp_path)).problems
    again = [Problem(f"{problem.id}-again", problem.position, format="locate", target="a1",
                     base_id=problem.id, difficulty=problem.difficulty,
                     covariates=problem.covariates, labels=problem.labels)
             for problem in whole[:100]]
    save(tmp_path / "bank.jsonl", [*whole, *again], {"game": "toydrop"})
    result = built(tmp_path, design={"per_cell": 100})
    assert result.counts["the same position again"] == 100
    assert result.counts["fit a cell"] == 240
    assert len({problem.base_id for problem in trials(result)}) == 200
    assert "the same position in another form: 100" in result.report()


def test_no_more_trials_of_a_cell_in_a_row_than_the_longest_streak(tmp_path):
    bank(tmp_path)
    for longest in (1, 2, 3):
        result = built(tmp_path, design={"per_cell": 40, "longest_streak": longest})
        for pack in result.packs:
            cells = [problem.labels["cell"] for problem in pack.problems]
            assert max(len(list(run)) for _, run in itertools.groupby(cells)) <= longest
            assert Counter(cells) == {"a": 20, "b": 20}
    with pytest.raises(ValueError, match="no order of {'all': 4} trials has 1 of one cell"):
        built(tmp_path, factor=[], design={"per_cell": 4, "runs": 1, "longest_streak": 1})


def test_controls_are_locate_trials_on_positions_the_design_leaves(tmp_path):
    result = design.build(design.read(DOCS / "chess-fork-pin.toml"))
    squares = {cell.id for cell in make_game("chess").board().cells}
    used = Counter(problem.base_id for problem in trials(result))
    assert max(used.values()) == 1
    for pack in result.packs:
        controls = [problem for problem in pack.problems if problem.labels["cell"] == "control"]
        assert len(controls) == 4 and len(pack.problems) == 28
        for control in controls:
            assert control.format == "locate" and control.target in squares
            assert control.labels == {"cell": "control"} and control.covariates["pieces"] > 2
    bank(tmp_path, 30)
    with pytest.raises(ValueError, match="12 controls, and 6 problems are left"):
        built(tmp_path, design={"controls": 6})


def test_a_judgement_is_asked_of_every_position_and_its_answer_is_the_rules(tmp_path):
    spec = design.read(DOCS / "chess-mate-judgement.toml")
    result = design.build(spec)
    game = make_game("chess")
    for problem in trials(result):
        assert problem.format == "judge" and problem.id.endswith("-mate_in_1")
        state = game.apply(game.decode(problem.position), problem.setup[0])
        assert problem.answer is game.judge(state, "mate_in_1")
        assert problem.labels["cell"] == ("yes" if problem.answer else "no")
        assert problem.question == (f"Can {game.player_names[game.to_move(state)]} give "
                                    f"checkmate with one move?")
        assert problem.base_id.startswith("lichess/") and problem.difficulty["rating"] >= 800
    assert Counter(problem.answer for problem in trials(result)) == {True: 20, False: 20}
    assert max(result.balance["spread"].values()) <= 0.15


def test_in_a_run_each_button_is_the_right_one_as_often_in_every_cell():
    spec = design.design_from({
        "design": {"env": "Chess-v0", "bank": "mate-in-1-choice", "per_cell": 16, "runs": 2},
        "factor": [{"name": "checks", "levels": {"few": {"checks_offered": [1, 2]},
                                                 "all": {"checks_offered": 4}}}]})
    result = design.build(spec)
    for pack in result.packs:
        buttons = Counter((problem.labels["cell"],
                           [candidate.correct for candidate in problem.candidates].index(True))
                          for problem in pack.problems)
        assert buttons == {(cell, button): 2 for cell in ("few", "all") for button in range(4)}
        for problem in pack.problems:
            assert len({candidate.move for candidate in problem.candidates}) == 4


# ---- written, proved, and the same everywhere ---------------------------------------------


def test_the_packs_are_written_with_their_report_and_every_trial_is_proved(tmp_path):
    result = design.build(design.read(DOCS / "go-capture-depth.toml"))
    written = design.write(result, tmp_path / "out")
    assert [path.name for path in written] == [
        "go-capture-depth-run-1.jsonl", "go-capture-depth-run-2.jsonl", "go-capture-depth.md"]
    for path, pack in zip(written, result.packs):
        assert load(path).problems == pack.problems
        assert prove("CaptureGo-v0", str(path), every=True) == 20
    report = written[-1].read_text(encoding="utf-8")
    assert report == result.report() and report.startswith("# go-capture-depth\n")
    for words in ("2 runs of 20 trials for `CaptureGo-v0`: 2 cells of 16 trials, and 4 "
                  "controls a run.", "| one | 200 | 16 |", "- stones: 0.", "(0.2 allowed)",
                  "| 1 | `go-capture-depth-run-1` | 20 |"):
        assert words in report, words


#: The ids of each example design's trials, in order, hashed: the same on every computer and
#: under every Python, or a draw depends on something it should not.
PINNED = {
    "chess-fork-pin": "5a3fef12e81301f8f74325733466495ff7e63b2688a30c40cb4d04a4608aef12",
    "chess-mate-judgement": "5519ae64fd21a70db9b3aebc8d5c0e2c280bd491473c547f4bb140e9a72338e8",
    "go-capture-depth": "cafd054c4ee4073c1c3eeffc020db7547e3c03134934b8c3714d30ac413628d3",
}


@pytest.mark.parametrize("name", sorted(PINNED))
def test_an_example_design_gives_the_same_trials_everywhere(name):
    result = design.build(design.read(DOCS / f"{name}.toml"))
    ids = "\n".join(f"{pack.name} {problem.id} {problem.labels['cell']}"
                    for pack in result.packs for problem in pack.problems)
    assert hashlib.sha256(ids.encode()).hexdigest() == PINNED[name]


def test_the_examples_meet_what_their_comments_say():
    fork_pin = design.build(design.read(DOCS / "chess-fork-pin.toml"))
    for problem in trials(fork_pin):
        if problem.labels["cell"] != "control":
            theme, difficulty = problem.labels["cell"].split("/")
            assert theme in problem.labels["themes"] and problem.covariates["moves"] == 2
            # Each is of the category, and from the pool that no course teaches with.
            assert problem.labels["category"] == f"tactics.{theme}"
            assert problem.labels["pool"] == "test"
            assert (problem.difficulty["rating"] <= 1300) == (difficulty == "easy")
    whites = {cell: sum(problem.covariates["white"] for problem in trials(fork_pin)
                        if problem.labels["cell"] == cell)
              for cell in ("fork/easy", "fork/hard", "pin/easy", "pin/hard")}
    assert len(set(whites.values())) == 1
    assert max(fork_pin.balance["spread"].values()) <= 0.2


def test_a_design_that_takes_from_outside_the_pool_for_trials_is_told_so(tmp_path):
    problems = [Problem(f"p{number:03d}", "-,-,- X", format="locate", target="b2",
                        labels={"group": "ab"[number % 2],
                                "pool": ("test", "teach", "more", "test")[number // 2 % 4]})
                for number in range(96)]
    save(tmp_path / "bank.jsonl", problems, {"game": "toydrop"})
    every = built(tmp_path, design={"per_cell": 8, "runs": 1})
    assert every.counts["of other pools"] == 48
    assert ("- the bank keeps a pool for trials, and 48 of the problems that fit the filter "
            "are of another pool") in every.report()
    kept = built(tmp_path, design={"per_cell": 8, "runs": 1}, filter={"pool": "test"})
    assert kept.counts["of other pools"] == 0 and "another pool" not in kept.report()
    assert {problem.labels["pool"] for problem in trials(kept)} == {"test"}
    # A bank with no pool for trials says nothing of pools.
    bank(tmp_path)
    assert "of other pools" not in built(tmp_path).counts


# ---- the command --------------------------------------------------------------------------


def run(capsys, *arguments: str) -> tuple[int, str]:
    with pytest.raises(SystemExit) as stopped:
        main(list(arguments))
    return stopped.value.code, capsys.readouterr().out


def test_the_command_shows_the_report_and_writes_only_when_told_where(tmp_path, capsys,
                                                                     monkeypatch):
    spec = str(DOCS / "go-capture-depth.toml")
    code, out = run(capsys, "design", spec)
    assert code == 0 and out.startswith("# go-capture-depth\n")
    assert "Nothing is written: give --out FOLDER" in out and not list(tmp_path.iterdir())
    code, out = run(capsys, "design", spec, "--out", str(tmp_path / "ses-01"))
    assert code == 0 and out.count("written: ") == 3
    first = load(tmp_path / "ses-01" / "go-capture-depth-run-1.jsonl")
    code, out = run(capsys, "design", spec, "--seed", "5", "--out", str(tmp_path / "other"))
    other = load(tmp_path / "other" / "go-capture-depth-run-1.jsonl")
    assert other.header["design"]["seed"] == 5 and other.problems != first.problems
    monkeypatch.chdir(tmp_path)                          # a pattern starts from here
    code, out = run(capsys, "design", spec, "--exclude", "ses-01/*.jsonl", "other/*.jsonl")
    # Two sessions of 40 trials, of which 9 were in both: 71 positions are left out.
    assert code == 0 and "- had before: 71, in 4 files" in out and "- fit a cell: 279" in out


def test_the_command_stops_with_why_a_design_cannot_be_read_or_met(tmp_path):
    with pytest.raises(SystemExit, match="design file .*: No such file"):
        main(["design", str(tmp_path / "missing.toml")])
    (tmp_path / "wrong.toml").write_text('[design]\nenv = "Go-v0"\nbank = "nope"\n'
                                         'per_cell = 2\n')
    with pytest.raises(SystemExit, match="neither a pack of go's"):
        main(["design", str(tmp_path / "wrong.toml")])
