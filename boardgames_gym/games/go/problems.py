"""The packs of Go, and how they are made.

``python -m boardgames_gym.games.go.problems`` writes them again, to the last byte: every
problem follows from :data:`SEED`. Positions come from games between two players who play at
random, more often where stones meet: beside a stone, to give an atari, to capture, to get
out of an atari. A position is kept as a problem only when the rules alone prove its answer:

``capture-1``
    The player to move can capture, with exactly one move.
``escape-1``
    A chain of the player to move is in atari and nothing can be captured; the move on the
    chain's last liberty leaves the other side nothing to capture, and no other move does.
``capture-2``
    Nothing can be captured now, and exactly one move leads to a capture whatever the other
    side answers: it gives an atari, the other side has no capture to answer with, and the
    move on the last liberty does not get out of it. The script plays that move.

For each size of :data:`SIZES` there are five packs, named with the size (``core-7x7``):

``core``
    The bank: the three kinds above, to play.
``capture``, ``capture-choice``, ``capture-judge``
    A capture with one move: to play; as a choice among four moves, the ones that give an
    atari first; and as the judgement "Can the player to move capture a stone with one
    move?", in pairs of positions with as many stones, where every position with no capture
    has a chain with two liberties left.
``cursor``
    A point to bring the cursor to.

No position is in two packs. A pack names its board's size and no other rule, and a problem
starts with nothing captured, so the packs are for Go and for capture-go alike. The problems
are this repository's own work, given to the public domain (CC0-1.0).
"""

from __future__ import annotations

import hashlib
import zlib
from pathlib import Path

from boardgames_gym.core.rng import Draws, mix
from boardgames_gym.game import make_game
from boardgames_gym.problems.files import save
from boardgames_gym.problems.model import Candidate, Problem

from . import Go, State

#: What every draw of the generator follows from.
SEED = 1
#: The sizes of board that have packs, each with the games its positions come from.
SIZES = {5: 900, 7: 350, 9: 220}
#: How many problems of each kind the bank has, and each of the other packs.
CORE = {"capture-1": 200, "escape-1": 150, "capture-2": 150}
COUNTS = {"capture": 150, "capture-choice": 150, "capture-judge": 150, "cursor": 50}
#: A game gives one position of a kind, then none of that kind for so many moves.
_APART = 6
#: A game gives positions from its sixth move until this part of the board is full: later
#: the board is crowded as no game played in earnest is.
_FULL = 0.5
_FOLDER = Path(__file__).parent / "packs"
_PROVENANCE = {"generator": "boardgames_gym.games.go.problems", "seed": SEED,
               "licence": "CC0-1.0"}
_PROMPTS = {"capture-1": "{side} to move: capture",
            "capture-2": "{side} to move: capture in two moves",
            "escape-1": "{side} to move: save the stones in atari"}


def _next_moves(game: Go, state: State) -> list[tuple[int, State]]:
    """The points the player to move may play on, each with a weight: more where stones
    meet, most for a capture, an atari or a way out of one; and the state each leads to."""
    mine, theirs = "XO"[state.turn], "XO"[1 - state.turn]
    my_ataris = game._in_atari(state.stones, mine)
    their_ataris = game._in_atari(state.stones, theirs)
    found = []
    for place in range(len(state.stones)):
        after = game._placed(state, place)
        if after is None:
            continue
        weight = 1
        if any(state.stones[near] != "." for near in game._near[place]):
            weight += 3
        if after.captures != state.captures:
            weight += 8
        if game._in_atari(after.stones, theirs) > their_ataris:
            weight += 6
        mine_after = game._in_atari(after.stones, mine)
        if mine_after < my_ataris:
            weight += 6
        elif mine_after > my_ataris:
            weight = 1          # a stone put in atari is seldom played
        found.append((weight, after))
    return found


def _fresh(game: Go, state: State) -> State:
    """The same stones, turn and ko, as the start of a problem: nothing captured or played
    yet, so that capture-go does not take the position for a game that is over."""
    return State(state.stones, state.turn, state.ko)


def _two_move_capture(game: Go, state: State) -> tuple[str, str, list[str]] | None:
    """In a position with no capture: the one move that leads to a capture whatever the
    answer, the move on the last liberty that the script answers with, and the moves that
    capture then; None when no move does, several do, or the one that does leaves the other
    side no such answer to show."""
    # Only a move on a liberty of a chain that has two gives an atari.
    giving_atari = sorted({liberty for _, liberties in game.chains(state, 1 - state.turn)
                           if len(liberties) == 2 for liberty in liberties},
                          key=game._places.get)
    working = []
    for name in giving_atari:
        after = game._placed(state, game._places[name])
        if after is None or game.capturing_moves(after):
            continue
        shown = None
        works = False
        for _, liberties in game.chains(after, 1 - state.turn):
            if len(liberties) != 1:
                continue
            extended = game._placed(after, game._places[liberties[0]])
            if extended is None:
                works = True            # no way out at all
            elif game.capturing_moves(extended):
                works = True
                shown = shown or (name, liberties[0], game.capturing_moves(extended))
            else:
                works, shown = False, None
                break                   # this chain gets out: the atari forces nothing
        if works:
            working.append(shown)
    return working[0] if len(working) == 1 and working[0] is not None else None


def _kinds(game: Go, state: State) -> dict[str, dict]:
    """What a position is, for each kind it is of, with what its problem needs."""
    captures = game.capturing_moves(state)
    kinds: dict[str, dict] = {"any": {}}
    if captures:
        kinds["yes"] = {}
        if len(captures) == 1:
            after = game.apply(state, captures[0])
            kinds["capture-1"] = {"line": (captures[0],),
                                  "target": after.captures[state.turn]}
        return kinds
    if any(len(liberties) == 2 for _, liberties in game.chains(state, 1 - state.turn)):
        kinds["no"] = {}
    in_atari = [liberties[0] for _, liberties in game.chains(state, state.turn)
                if len(liberties) == 1]
    if len(in_atari) == 1:
        saved = game._placed(state, game._places[in_atari[0]])
        if saved is not None and not game.capturing_moves(saved):
            kinds["escape-1"] = {"line": (in_atari[0],), "target": 0}
    forced = _two_move_capture(game, state)
    if forced is not None:
        first, answer, then = forced
        extended = game.apply(game.apply(state, first), answer)
        taken = game.apply(extended, then[0]).captures[state.turn]
        kinds["capture-2"] = {"line": (first, answer, then[0]), "accept": tuple(then[1:]),
                              "target": taken}
    return kinds


def positions(size: int) -> dict[str, list[tuple[State, dict]]]:
    """The positions of the size's games, by kind, each once, with what its problem needs;
    each kind's in a drawn order."""
    game = make_game("go", size=size)
    found: dict[str, list[tuple[State, dict]]] = {
        kind: [] for kind in ("capture-1", "escape-1", "capture-2", "yes", "no", "any")}
    seen: set[str] = set()
    for number in range(SIZES[size]):
        draws = Draws(mix(SEED, size, number))
        state = game.initial()
        last_taken = {kind: -_APART for kind in found}
        for ply in range(int(_FULL * size * size)):
            moves = _next_moves(game, state)
            if not moves:
                break
            fresh = _fresh(game, state)
            text = game.encode(fresh)
            if ply >= 6 and text not in seen:
                seen.add(text)
                for kind, needs in _kinds(game, fresh).items():
                    if ply - last_taken[kind] >= _APART:
                        last_taken[kind] = ply
                        found[kind].append((fresh, needs))
            state = moves[draws.weighted([weight for weight, _ in moves])][1]
    return {kind: Draws(mix(SEED, size, zlib.crc32(kind.encode()))).shuffled(states)
            for kind, states in found.items()}


def packs(size: int) -> dict[str, list[Problem]]:
    """The five packs of a size, by name."""
    game = make_game("go", size=size)
    found = positions(size)
    used: set[str] = set()

    def take(kind: str, count: int, what: str) -> list[tuple[State, dict]]:
        """The first ``count`` positions of a kind that no pack has yet."""
        taken = []
        for state, needs in found[kind]:
            if len(taken) == count:
                break
            if state.stones + str(state.turn) not in used:
                used.add(state.stones + str(state.turn))
                taken.append((state, needs))
        if len(taken) < count:
            raise RuntimeError(f"go {size}x{size}: {len(taken)} positions for {what}, {count} "
                               f"wanted: play more games")
        return taken

    def problem(number: int, kind: str, state: State, **fields) -> Problem:
        text = game.encode(state)
        return Problem(
            f"{kind}-{number:03d}", text,
            base_id=f"go-{size}x{size}/{hashlib.sha256(text.encode()).hexdigest()[:12]}",
            labels={"family": kind, "size": size}, provenance=_PROVENANCE,
            **{"covariates": game.features(state), **fields})

    def to_play(number: int, kind: str, state: State, needs: dict) -> Problem:
        side = game.player_names[state.turn]
        return problem(number, kind, state, line=needs["line"],
                       accept=needs.get("accept", ()), prompt=_PROMPTS[kind].format(side=side),
                       difficulty={"depth": (len(needs["line"]) + 1) // 2},
                       covariates={**game.features(state), "target": needs["target"]})

    core = [to_play(number, kind, state, needs) for kind, count in CORE.items()
            for number, (state, needs) in enumerate(take(kind, count, f"the bank's {kind}"), 1)]
    capture = [to_play(number, "capture-1", state, needs) for number, (state, needs)
               in enumerate(take("capture-1", COUNTS["capture"], "capture"), 1)]
    choices = []
    for state, needs in found["capture-1"]:
        if len(choices) == COUNTS["capture-choice"]:
            break
        if state.stones + str(state.turn) in used:
            continue
        made = _as_choice(game, state, needs["line"][0], len(choices) + 1, problem)
        if made is not None:
            used.add(state.stones + str(state.turn))
            choices.append(made)
    if len(choices) < COUNTS["capture-choice"]:
        raise RuntimeError(f"go {size}x{size}: {len(choices)} choices, "
                           f"{COUNTS['capture-choice']} wanted: play more games")
    return {f"core-{size}x{size}": core, f"capture-{size}x{size}": capture,
            f"capture-choice-{size}x{size}": choices,
            f"capture-judge-{size}x{size}": _judgements(game, found, used, problem),
            f"cursor-{size}x{size}": [
                problem(number, "locate", state, format="locate",
                        target=Draws(mix(SEED, size, zlib.crc32(b"cursor"), number)).choice(
                            [cell.id for cell in game.board().cells]))
                for number, (state, _) in enumerate(take("any", COUNTS["cursor"], "cursor"), 1)]}


def _as_choice(game: Go, state: State, right: str, number: int, problem) -> Problem | None:
    """The capture among three moves that capture nothing, the ones that give an atari
    first; None when the position has fewer than three other moves."""
    theirs = "XO"[1 - state.turn]
    ataris = game._in_atari(state.stones, theirs)
    draws = Draws(mix(SEED, game.size, zlib.crc32(game.encode(state).encode())))

    def plainness(move: str) -> int:
        after = game.apply(state, move)
        if game._in_atari(after.stones, theirs) > ataris:
            return 0
        beside = any(state.stones[near] == theirs for near in game._near[game._places[move]])
        return 1 if beside else 2

    others = [move for move in game.legal_moves(state) if move not in (right, "pass")]
    if len(others) < 3:
        return None
    foils = sorted(draws.shuffled(others), key=plainness)[:3]
    offered = draws.shuffled([Candidate(right, True), *(Candidate(move) for move in foils)])
    side = game.player_names[state.turn]
    return problem(number, "capture-choice", state, format="choice", candidates=tuple(offered),
                   prompt=f"{side}: which move captures?", difficulty={"depth": 1},
                   covariates={**game.features(state),
                               "ataris_offered": sum(plainness(move) == 0 for move in foils)})


def _judgements(game: Go, found: dict, used: set[str], problem) -> list[Problem]:
    """"Can the player to move capture a stone with one move?": as many positions where
    they can as where they cannot, in pairs with as many stones on the board."""
    def unused(kind: str) -> list[State]:
        return [state for state, _ in found[kind] if state.stones + str(state.turn) not in used]

    cannot = unused("no")
    pairs: list[tuple[State, State]] = []
    for can in unused("yes"):
        if len(pairs) == COUNTS["capture-judge"] // 2:
            break
        stones = len(can.stones) - can.stones.count(".")
        match = next((state for state in cannot
                      if len(state.stones) - state.stones.count(".") == stones), None)
        if match is not None:
            cannot.remove(match)
            pairs.append((can, match))
    if len(pairs) < COUNTS["capture-judge"] // 2:
        raise RuntimeError(f"go {game.size}x{game.size}: {len(pairs)} pairs of judgements, "
                           f"{COUNTS['capture-judge'] // 2} wanted: play more games")
    in_turn = [(state, answer) for pair in pairs for state, answer in zip(pair, (True, False))]
    made = []
    order = Draws(mix(SEED, game.size, zlib.crc32(b"judge"))).shuffled(in_turn)
    for number, (state, answer) in enumerate(order, 1):
        used.add(state.stones + str(state.turn))
        side = game.player_names[state.turn]
        made.append(problem(number, "capture-judge", state, format="judge", answer=answer,
                            question=game.judgements["capture_in_1"].format(side=side)))
    return made


_TITLES = {"core": "the bank: capture with one move, save the stones in atari, capture in two",
           "capture": "capture with one move", "capture-choice": "which move captures?",
           "capture-judge": "can the player to move capture with one move?",
           "cursor": "bring the cursor to a point"}


def write(folder: Path = _FOLDER) -> list[Path]:
    """Write every pack to ``folder``, and return the files."""
    folder.mkdir(exist_ok=True)
    written = []
    for size in SIZES:
        for name, problems in packs(size).items():
            header = {"title": f"Go on {size} lines, {_TITLES[name.rsplit('-', 1)[0]]}",
                      "game": "go", "rules": {"size": size}, "licence": "CC0-1.0",
                      "author": "the boardgames-gym authors",
                      "generator": "python -m boardgames_gym.games.go.problems", "seed": SEED}
            path = folder / f"{name}.jsonl"
            save(path, problems, header)
            written.append(path)
    return written


if __name__ == "__main__":
    for path in write():
        print(path)
