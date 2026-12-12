"""Programs: which of a pack's problems to play, in what order, and what follows each attempt.

A :class:`Program` holds the rules (how often a problem has to be passed, how many attempts it
gets, whether a fail plays it again, how many rounds through the pack, shuffled or not); a
:class:`Run` is where a player or an agent is in one, and takes each attempt's outcome. A run
plays through any env made with the same pack:

.. code-block:: python

    env = MoveActions(gymnasium.make("TicTacToe-v0", problems="tictactoe"))
    run = Run(Program(passes=2, attempts=5), env.unwrapped.pack)
    while not run.finished:
        observation, info = env.reset(seed=run.seed, options={"problem": run.current})
        terminated = False
        while not terminated:
            observation, reward, terminated, _, info = env.step(policy(observation, info))
        run.record(info["outcome"], info["reason"])

A run's :meth:`~Run.state` is plain data that :meth:`Run.resume` takes back, so a run can stop
and go on later, in another process.

A curriculum outside this package drives the same thing with the env's arguments and seeds
alone: its own rules decide what comes next. (The module follows soccar-gym's programs of
scenarios, by the same author.)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..core.rng import Draws, mix
from .model import OUTCOMES, Pack

#: What a failed attempt is followed by: the same problem again, or the next one.
ON_FAIL = ("retry", "next")


@dataclass(frozen=True)
class Program:
    """The rules of a run through a pack.

    :ivar problems: the problems to play, by id or place, in order; empty for the whole pack
        in its own order.
    :ivar passes: how many times a problem has to be passed before the next one.
    :ivar attempts: how many attempts a problem gets at most before the next one, passed or
        not; None for as many as it takes.
    :ivar on_fail: ``"retry"``, the same problem again (while it has attempts left), or
        ``"next"``, on to the next one.
    :ivar rounds: how many times through the problems; None for round after round, without
        end.
    :ivar shuffle: whether each round plays the problems in an order of its own, drawn from
        ``seed``.
    :ivar seed: what the shuffled orders and each attempt's own seed follow from.
    :raises ValueError: a rule is out of range.
    """

    problems: tuple[int | str, ...] = ()
    passes: int = 1
    attempts: int | None = None
    on_fail: str = "retry"
    rounds: int | None = 1
    shuffle: bool = False
    seed: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "problems", tuple(self.problems))
        for name, may_be_none in (("passes", False), ("attempts", True), ("rounds", True)):
            value = getattr(self, name)
            if value is None and may_be_none:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"program {name} {value!r}: a whole number, at least 1"
                                 + (", or None" if may_be_none else ""))
        if self.on_fail not in ON_FAIL:
            raise ValueError(f"program on_fail {self.on_fail!r}: one of {list(ON_FAIL)}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError(f"program seed {self.seed!r}: a whole number, 0 or more")
        if self.attempts is not None and self.attempts < self.passes:
            raise ValueError(f"program attempts {self.attempts}: fewer than its passes "
                             f"({self.passes}), which no problem could reach")


@dataclass(frozen=True)
class Attempt:
    """One attempt of a run, as it was recorded.

    :ivar problem: the problem's id.
    :ivar outcome: ``passed`` or ``failed``.
    :ivar reason: why it ended.
    :ivar seed: the seed the attempt was played with.
    :ivar round: the round of the run it was played in.
    """

    problem: str
    outcome: str
    reason: str = ""
    seed: int = 0
    round: int = 0


@dataclass
class Run:
    """Where a player is in ``program``, played with ``pack``.

    :raises ValueError: the program names a problem that the pack does not have.
    """

    program: Program
    pack: Pack
    round: int = 0
    position: int = 0
    passes: int = 0
    attempts: int = 0
    results: list[Attempt] = field(default_factory=list)

    def __post_init__(self) -> None:
        chosen = self.program.problems or range(len(self.pack.problems))
        self._places = tuple(self.pack.index(problem) for problem in chosen)

    @property
    def order(self) -> tuple[int, ...]:
        """This round's problems, by their places in the pack, in the order they are played."""
        if not self.program.shuffle:
            return self._places
        return tuple(Draws(mix(self.program.seed, self.round)).shuffled(self._places))

    @property
    def finished(self) -> bool:
        """Whether every round is played."""
        return self.program.rounds is not None and self.round >= self.program.rounds

    @property
    def current(self) -> int | None:
        """The place in the pack of the problem to play now; None once the run is finished."""
        return None if self.finished else self.order[self.position]

    @property
    def seed(self) -> int:
        """The seed of the attempt to play now: the program's, plus the attempts so far."""
        return self.program.seed + len(self.results)

    def record(self, outcome: str, reason: str = "") -> None:
        """Take the outcome of an attempt at the current problem, and move on as the program
        says.

        :raises ValueError: the run is finished, or ``outcome`` is neither ``"passed"`` nor
            ``"failed"``.
        """
        if self.finished:
            raise ValueError("the run is finished")
        if outcome not in OUTCOMES:
            raise ValueError(f"outcome {outcome!r}: one of {list(OUTCOMES)}")
        name = self.pack.problems[self.current].id
        self.results.append(Attempt(name, outcome, reason, self.seed, self.round))
        self.attempts += 1
        self.passes += outcome == "passed"
        program = self.program
        if (self.passes >= program.passes
                or (program.attempts is not None and self.attempts >= program.attempts)
                or (outcome == "failed" and program.on_fail == "next")):
            self.step(1)

    def step(self, by: int = 1) -> None:
        """Leave the current problem for the one ``by`` places on (back, if negative), into
        the next round past the last one, and no further back than the round's first."""
        if self.finished:
            return
        self.passes = self.attempts = 0
        self.position = max(self.position + by, 0)
        if self.position >= len(self._places):
            self.position = 0
            self.round += 1

    def summary(self) -> dict[str, dict[str, int]]:
        """For each problem attempted, in the order first played: its attempts and its
        passes."""
        summary: dict[str, dict[str, int]] = {}
        for attempt in self.results:
            entry = summary.setdefault(attempt.problem, {"attempts": 0, "passes": 0})
            entry["attempts"] += 1
            entry["passes"] += attempt.outcome == "passed"
        return summary

    def state(self) -> dict[str, Any]:
        """The run as plain data (JSON's types), which :meth:`resume` takes back."""
        program = self.program
        return {
            "pack": self.pack.name, "sha256": self.pack.sha256,
            "program": {"problems": list(program.problems), "passes": program.passes,
                        "attempts": program.attempts, "on_fail": program.on_fail,
                        "rounds": program.rounds, "shuffle": program.shuffle,
                        "seed": program.seed},
            "round": self.round, "position": self.position, "passes": self.passes,
            "attempts": self.attempts,
            "results": [[attempt.problem, attempt.outcome, attempt.reason, attempt.seed,
                         attempt.round] for attempt in self.results],
        }

    @classmethod
    def resume(cls, state: Mapping[str, Any], pack: Pack) -> Run:
        """The run that ``state`` was taken of, to go on with ``pack``.

        :raises ValueError: the state is not a run's, or not of this pack as it is now.
        """
        try:
            if (state["pack"], state["sha256"]) != (pack.name, pack.sha256):
                raise ValueError(f"the run was of pack {state['pack']!r} "
                                 f"({str(state['sha256'])[:12]}), not of {pack.name!r} as it is "
                                 f"now ({pack.sha256[:12]})")
            rules = dict(state["program"])
            rules["problems"] = tuple(rules["problems"])
            run = cls(Program(**rules), pack, *(_count(state, key) for key in (
                "round", "position", "passes", "attempts")),
                results=[Attempt(*_attempt(entry)) for entry in state["results"]])
        except (KeyError, TypeError) as error:
            raise ValueError(f"not the state of a run: {error!r}") from None
        if not run.finished and run.position >= len(run.order):
            raise ValueError(f"not the state of a run: position {run.position} of "
                             f"{len(run.order)} problems")
        return run


def _count(state: Mapping[str, Any], key: str) -> int:
    value = state[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise TypeError(f"{key} {value!r}")
    return value


def _attempt(entry: Sequence[Any]) -> tuple[Any, ...]:
    problem, outcome, reason, seed, round_ = entry
    if outcome not in OUTCOMES or not isinstance(problem, str):
        raise TypeError(f"attempt {list(entry)!r}")
    return problem, outcome, str(reason), int(seed), int(round_)
