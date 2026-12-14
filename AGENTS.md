# Rules for changing this repository

These rules hold for people and for coding agents. To add a game, follow [docs/add-a-game.md](docs/add-a-game.md).

## What is where

| Path | What it holds |
|---|---|
| `boardgames_gym/game.py` | The game interface (`Game`, `Board`, `Cell`, `Tile`, `Zone`, `Choice`, `Piece`, `Result`) and the registry |
| `boardgames_gym/games/<name>/` | One game: its rules, notation, board and pieces. `go` is the reference for a move that is one cell, `chess` for a move from cell to cell |
| `boardgames_gym/env.py` | `BoardEnv`, the one env class every game is played in |
| `boardgames_gym/core/` | The buttons, the picks and the cursor, the draws |
| `boardgames_gym/render/` | Where things are in a frame, what a frame shows, how it is drawn |
| `boardgames_gym/bots/` | The bots and their specs |
| `boardgames_gym/problems/` | Problems, packs and their files, categories, which problem an episode plays, programs, trials by design |
| `boardgames_gym/testing/` | The conformance suite and the `boardgames-check` command |
| `boardgames_gym/wrappers.py` | `MoveActions`, for agents that think in moves |
| `boardgames_gym/play/` | `boardgames-play`: the start menu as data, the settings kept, the window |
| `tests/toys.py`, `tests/broken.py` | Toy games that use every part of the interface; broken games the suite must catch |

## The rules

1. **A game lives in `boardgames_gym/games/<name>/` and nowhere else.** Its rules, its notation, its board and its pieces all go there. *Why:* a participant and a model must play the same rules, and one folder is something a reviewer can read whole.

2. **A game says what is picked. It never handles a button or a cursor.** Express input with `picks`, `pick_paths`, `confirm`, `forced` and `preview`, and with the board's tiles, zones and choices. *Why:* the twelve buttons must do the same thing in every game, and the core logs and replays them.

3. **The core changes last, and it never names a game.** When a game needs something the core lacks, add a feature any game could use, a toy game in `tests/toys.py` that uses it, and a check in `boardgames_gym/testing/conformance.py`. Say in the commit why the game could not do without it. *Why:* a special case for one game breaks the others. `tests/test_core_knows_no_game.py` enforces the second half.

4. **Nothing reads a clock, and nothing is drawn but from the seed.** No `time`, no `random`, no `os.environ`, no global and no attribute that changes after `__init__`. Never iterate over a set: sort it first. A game's randomness is a `CHANCE` move; a bot's comes from the seed it is given (`boardgames_gym.core.rng.Draws`). *Why:* an episode must replay bit for bit from its seed and its actions, in another process and on another computer.

5. **A state is never changed.** `apply` returns a new state. A rule that looks at the past (a repetition, a ko) keeps that past in the state. *Why:* a savestate rebuilds a state by playing the moves again, and bots and the env share states.

6. **Only what is free to give on.** Every file that is not this repository's own code, or its own writing beside the code (a game's `categories.toml`), has an entry in `PROVENANCE.toml`: its source, its author, its licence, its hash. The licence is one of the open ones listed in `tests/test_provenance.py`. A non-commercial licence is refused. So is a file whose licence is not stated at its source. The same holds for problems. *Why:* the repository is GPL-3.0-or-later, and its frames and its problems are published with the data recorded on them.

7. **A game is done when `uv run boardgames-check <game>` passes.** No check is skipped or weakened for a game. *Why:* the suite is the list of what the core relies on.

8. **A commit says what was checked.** Its message ends with `Checked:` (the commands run, and what they gave) and `Not checked:` (what was not run, and why). *Why:* a reviewer sees what is known and what is assumed.

## Before a commit

```bash
uv run ruff check .
uv run pytest
uv run boardgames-check <game>     # for each game that changed
```

## Writing code here

- A docstring says what the thing is and does, in plain words. `:raises ValueError:` names what is refused.
- Arguments are checked where they come in: a game's `__init__`, the env's. The error says what is wrong and what is allowed.
- Names are whole words. Lines are 100 characters at most.
- A heavy import (pygame's drawing) happens where it is used, not at the top of a module every user imports.
