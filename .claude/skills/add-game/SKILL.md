---
name: add-game
description: Add a board game to boardgames-gym, or change one. Use when asked to implement, port or fix a game under boardgames_gym/games/.
---

# Add a game

Read `AGENTS.md` (the eight rules) and `docs/add-a-game.md` (the steps and the table of which part of the interface serves which need). Read `tests/toys.py` whole: its three toy games are the pattern of a small game. Read `boardgames_gym/games/go/__init__.py` for a full one. Read the docstrings of `boardgames_gym/game.py` for each member you write.

## Checklist

- [ ] The game is one folder, `boardgames_gym/games/<name>/`, and nothing outside `games/` changed.
- [ ] `name` is the folder's name. `piece_codes` uses painters that exist (`disc`, `stone`, `letter`, with the colours of `boardgames_gym/render/draw.py`; `sprite` for a PNG file of the game's own).
- [ ] `__init__` checks every rule option and raises `ValueError` with what is allowed.
- [ ] `describe()` returns exactly the options `__init__` takes.
- [ ] The state is a frozen dataclass of tuples, strings and numbers. It holds the past the rules look at.
- [ ] The module's docstring states the rules, the text of a state with an example, and the notation of a move.
- [ ] `apply` raises `ValueError` for a move that is not legal.
- [ ] `register_env` gives each env id, at the bottom of the file.
- [ ] `uv run boardgames-check <name>` passes every check.
- [ ] `uv run boardgames-check <name> --frames <folder>` was run, and you looked at the pictures.
- [ ] `menu` names the rules a player may change in the start menu, if any, and `uv run boardgames-play --game <Name>-v0 --ticks 60` starts.
- [ ] `tests/test_<name>.py` tests the rules themselves: wins, draws, refusals, the notation.
- [ ] If the game has packs: each problem's answer is proved, the packs are what `games/<name>/problems.py` writes from its seed, each pack file has a `PROVENANCE.toml` entry, and `uv run boardgames-check <name> -k problems` passes.
- [ ] If the game has `categories.toml`: each problem that names a category names one of the file, with its stage, and `uv run boardgames-problems categories <name>` shows a count for each.
- [ ] If the game has `judgements`: each has its words, `judge` answers `True` or `False` from the rules alone and refuses a name it does not have, and `uv run boardgames-check <name> -k judgements` passes.
- [ ] The README's table has the game's row.
- [ ] `uv run ruff check .` and `uv run pytest` pass.
- [ ] The commit message ends with `Checked:` and `Not checked:`.

## Traps

- Never iterate over a set. `sorted(a_set)` is fine.
- Never import `time` or `random`, and never read `os.environ`, in a game.
- Never keep a cache on `self` that grows during play. A table built in `__init__` is fine.
- Never handle a button, a cursor or a selection in a game. Say what is picked with `picks`.
- Two moves must not share their picks, and one move's picks must not start another's. The `playouts` check reports the two moves that clash.
- A pass that is the only legal move is `forced`. A pass the player may choose is a `Tile`, with `confirm`.
- A move reached by two orders of picks is one move with two `pick_paths`, not two moves.
- A player who moves again is `to_move` returning the same player. It is not a longer move.
- `board()` must not depend on a state.
- If the game needs something the core lacks, stop. Rule 3 of `AGENTS.md` says what a core change needs, and the person you work for decides whether to make it.
- Every asset needs a `PROVENANCE.toml` entry with an open licence. If its source states no licence, do not use it.
