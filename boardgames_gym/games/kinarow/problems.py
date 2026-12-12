"""The packs of k in a row, and how they are made.

``python -m boardgames_gym.games.kinarow.problems`` writes them again, to the last byte: every
problem follows from :data:`SEED`. Each is found in random games and kept only when the rules
alone prove its answer:

``win``
    The player to move has exactly one move that wins at once (``play`` and ``choice``).
``block``
    The player to move cannot win at once, the other side threatens to in exactly one place,
    and playing there leaves no threat (``play`` and ``choice``).
``judge``
    "Can the player to move win with one move?": as many positions where they can as where
    they cannot, paired by how many discs are on the board.
``locate``
    A cell to bring the cursor to, on positions of the same games: the same presses as a
    move, and no move to think of.

The problems are this repository's own work, given to the public domain (CC0-1.0).
"""

from __future__ import annotations

from pathlib import Path

from boardgames_gym.core.rng import Draws, mix
from boardgames_gym.game import make_game
from boardgames_gym.problems.files import save
from boardgames_gym.problems.model import Candidate, Problem

from . import State

#: What every draw of the generator follows from.
SEED = 1
#: The packs, each with the rules it is for and the random games its positions come from.
PACKS = {
    "tictactoe": ({"rows": 3, "cols": 3, "k": 3, "gravity": False}, 300),
    "fourinarow": ({"rows": 4, "cols": 9, "k": 4, "gravity": False}, 150),
    "connectfour": ({"rows": 6, "cols": 7, "k": 4, "gravity": True}, 150),
}
#: How many problems of each kind a pack has.
COUNTS = {"win": 24, "block": 24, "choice-win": 12, "choice-block": 12, "judge": 24,
          "locate": 12}
_FOLDER = Path(__file__).parent / "packs"
_PROVENANCE = {"generator": "boardgames_gym.games.kinarow.problems", "seed": SEED,
               "licence": "CC0-1.0"}


def _wins(game, state: State) -> list[str]:
    """The moves that win at once for the player to move."""
    wins = []
    for move in game.legal_moves(state):
        result = game.result(game.apply(state, move))
        if result is not None and result.winner == state.turn:
            wins.append(move)
    return wins


def _positions(game, games: int, draws: Draws) -> dict[str, dict]:
    """Positions of random games, by their text, each with what the rules say of it: the
    moves that win at once, the one move that stops the other side, the discs on the board."""
    found: dict[str, dict] = {}
    for _ in range(games):
        state = game.initial()
        while game.result(state) is None:
            text = game.encode(state)
            if text not in found:
                wins = _wins(game, state)
                threats = _wins(game, State(state.grid, 1 - state.turn))
                block = None
                if not wins and len(threats) == 1:
                    after = game.apply(state, threats[0])
                    # Stopped for good: the move must not open another way to win at once.
                    if game.result(after) is None and not _wins(game, after):
                        block = threats[0]
                found[text] = {"wins": wins, "block": block,
                               "discs": sum(disc != "." for row in state.grid for disc in row),
                               "legal": len(game.legal_moves(state))}
            state = game.apply(state, draws.choice(game.legal_moves(state)))
    return found


def _candidates(game, text: str, right: str, draws: Draws) -> tuple[Candidate, ...]:
    """The right move among up to three of the other legal moves, in a drawn order."""
    others = [move for move in game.legal_moves(game.decode(text)) if move != right]
    offered = [Candidate(right, True), *(Candidate(move) for move in draws.shuffled(others)[:3])]
    return tuple(draws.shuffled(offered))


def problems(name: str) -> list[Problem]:
    """The problems of the pack ``name``, in their order."""
    rules, games = PACKS[name]
    game = make_game("kinarow", **rules)
    draws = Draws(mix(SEED, *name.encode()))
    found = _positions(game, games, draws)
    texts = draws.shuffled(sorted(found))
    names = game.player_names
    made: list[Problem] = []

    def add(kind: str, number: int, text: str, **fields) -> None:
        facts = found[text]
        made.append(Problem(
            f"{kind}-{number:03d}", text, covariates={"discs": facts["discs"],
                                                      "legal": facts["legal"]},
            labels={"family": kind}, provenance=_PROVENANCE, **fields))

    # With one legal move there is nothing to solve.
    winning = [text for text in texts
               if len(found[text]["wins"]) == 1 and found[text]["legal"] >= 2]
    blocking = [text for text in texts
                if found[text]["block"] is not None and found[text]["legal"] >= 2]
    for kind, pool, key in (("win", winning, "wins"), ("block", blocking, "block")):
        goal = "and win" if kind == "win" else ": stop the other side"
        asked = "which move wins?" if kind == "win" else "which move stops the other side?"
        plays, choices = pool[:COUNTS[kind]], pool[COUNTS[kind]:][:COUNTS[f"choice-{kind}"]]
        for number, text in enumerate(plays, 1):
            mover = names[game.decode(text).turn]
            right = found[text][key][0] if kind == "win" else found[text][key]
            add(kind, number, text, line=(right,), any_win=kind == "win",
                prompt=f"{mover} to move {goal}".replace(" :", ":"))
        for number, text in enumerate(choices, 1):
            mover = names[game.decode(text).turn]
            right = found[text][key][0] if kind == "win" else found[text][key]
            add(f"choice-{kind}", number, text, format="choice",
                candidates=_candidates(game, text, right, draws), prompt=f"{mover}: {asked}")
    for kind, pool in (("win", winning), ("block", blocking)):
        wanted = COUNTS[kind] + COUNTS[f"choice-{kind}"]
        if len(pool) < wanted:
            raise RuntimeError(f"pack {name}: {len(pool)} {kind} positions in {games} random "
                               f"games, {wanted} wanted: play more games")
    yes = [text for text in texts if found[text]["wins"]]
    no = [text for text in texts if not found[text]["wins"]]
    pairs = []
    for text in yes:
        # A position where they cannot, with as many discs on the board.
        match = next((other for other in no if found[other]["discs"] == found[text]["discs"]),
                     None)
        if match is not None:
            no.remove(match)
            pairs.append((text, match))
        if len(pairs) == COUNTS["judge"] // 2:
            break
    judged = draws.shuffled([(text, answer) for pair in pairs
                             for text, answer in zip(pair, (True, False))])
    for number, (text, answer) in enumerate(judged, 1):
        mover = names[game.decode(text).turn]
        add("judge", number, text, format="judge", answer=answer,
            question=game.judgements["win_in_1"].format(side=mover))
    cells = [cell.id for cell in game.board().cells]
    for number, text in enumerate(texts[:COUNTS["locate"]], 1):
        add("locate", number, text, format="locate", target=draws.choice(cells))
    return made


def write(folder: Path = _FOLDER) -> list[Path]:
    """Write every pack to ``folder``, and return the files."""
    folder.mkdir(exist_ok=True)
    written = []
    for name, (rules, _) in PACKS.items():
        header = {
            "title": f"{name}: win, block, judge, locate",
            "description": "One move wins; one move stops the other side; can the player to "
                           "move win with one move; bring the cursor to a cell. Each answer "
                           "is proved by the rules.",
            "game": "kinarow", "rules": rules, "licence": "CC0-1.0",
            "author": "the boardgames-gym authors",
            "generator": "python -m boardgames_gym.games.kinarow.problems", "seed": SEED,
        }
        path = folder / f"{name}.jsonl"
        save(path, problems(name), header)
        written.append(path)
    return written


if __name__ == "__main__":
    for path in write():
        print(path)
