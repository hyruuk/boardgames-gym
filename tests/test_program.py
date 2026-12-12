"""Programs: what follows each attempt, and a run that stops and goes on."""

import json

import pytest

from boardgames_gym.problems.model import Pack, problem_from
from boardgames_gym.problems.program import Program, Run

PACK = Pack("mine", tuple(problem_from({"id": name, "position": "x", "line": ["a"]})
                          for name in ("one", "two", "three")))


def played(run: Run, outcomes: str) -> list[str]:
    """The problems a run plays when its attempts end as ``outcomes`` says: ``p`` a pass,
    ``f`` a fail."""
    seen = []
    for outcome in outcomes:
        if run.finished:
            break
        seen.append(PACK.problems[run.current].id)
        run.record("passed" if outcome == "p" else "failed")
    return seen


def test_a_pass_goes_on_and_a_fail_plays_the_problem_again():
    run = Run(Program(), PACK)
    assert played(run, "pffpp") == ["one", "two", "two", "two", "three"]
    assert run.finished and run.current is None
    assert run.summary() == {"one": {"attempts": 1, "passes": 1},
                             "two": {"attempts": 3, "passes": 1},
                             "three": {"attempts": 1, "passes": 1}}
    with pytest.raises(ValueError, match="finished"):
        run.record("passed")


def test_passes_attempts_and_on_fail_decide_when_a_problem_is_left():
    assert played(Run(Program(passes=2), PACK), "ppfpp") == ["one", "one", "two", "two", "two"]
    assert played(Run(Program(attempts=2), PACK), "ffpff") == [
        "one", "one", "two", "three", "three"]
    assert played(Run(Program(on_fail="next"), PACK), "fff") == ["one", "two", "three"]
    assert played(Run(Program(problems=("three", 0)), PACK), "pp") == ["three", "one"]


def test_rounds_go_through_the_pack_again_each_shuffled_in_its_own_order():
    run = Run(Program(rounds=3, shuffle=True, seed=4), PACK)
    rounds = [played(run, "ppp") for _ in range(3)]
    assert all(sorted(one) == ["one", "three", "two"] for one in rounds) and run.finished
    again = Run(Program(rounds=3, shuffle=True, seed=4), PACK)
    assert [played(again, "ppp") for _ in range(3)] == rounds
    assert len({tuple(one) for one in rounds}) > 1
    endless = Run(Program(rounds=None), PACK)
    assert len(played(endless, "p" * 50)) == 50 and not endless.finished


def test_each_attempt_has_a_seed_of_its_own_and_a_step_leaves_the_problem():
    run = Run(Program(seed=10), PACK)
    seeds = []
    for outcome in ("failed", "failed", "passed"):
        seeds.append(run.seed)
        run.record(outcome, "why")
    assert seeds == [10, 11, 12] and [attempt.reason for attempt in run.results] == ["why"] * 3
    run.step(1)
    assert PACK.problems[run.current].id == "three"
    run.step(-5)
    assert PACK.problems[run.current].id == "one"


def test_a_run_stops_and_goes_on_from_its_state_in_another_process():
    run = Run(Program(passes=2, rounds=2, shuffle=True, seed=3), PACK)
    played(run, "pfp")
    state = json.loads(json.dumps(run.state()))
    resumed = Run.resume(state, PACK)
    assert played(resumed, "ppppppp") == played(run, "ppppppp")
    assert resumed.results == run.results
    other = Pack("mine", PACK.problems[:2])
    with pytest.raises(ValueError, match="not of 'mine' as it is now"):
        Run.resume(state, other)
    for broken in ({}, {**state, "round": -1}, {**state, "results": [["one", "won", "", 0, 0]]},
                   {**state, "position": 7}):
        with pytest.raises(ValueError, match="not the state of a run"):
            Run.resume(broken, PACK)


@pytest.mark.parametrize("rules, message", [
    ({"passes": 0}, "passes"), ({"attempts": 0}, "attempts"), ({"rounds": 0}, "rounds"),
    ({"on_fail": "stop"}, "on_fail"), ({"seed": -1}, "seed"), ({"passes": True}, "passes"),
    ({"passes": 3, "attempts": 2}, "fewer than its passes")])
def test_a_rule_out_of_range_is_refused(rules, message):
    with pytest.raises(ValueError, match=message):
        Program(**rules)


def test_a_program_that_names_a_problem_the_pack_lacks_and_a_wrong_outcome_are_refused():
    with pytest.raises(ValueError, match="has no problem"):
        Run(Program(problems=("four",)), PACK)
    with pytest.raises(ValueError, match="outcome"):
        Run(Program(), PACK).record("won")
