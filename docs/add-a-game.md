# Add a game

A game is one folder, `boardgames_gym/games/<name>/`, with one class. The core gives it everything else: the env and its twelve buttons, the cursor, the frames, a bot that plays at random, savestates, and the checks that say when it is done. `boardgames_gym/games/go/` is the example of a game whose move is one cell: its rules, a pass that asks "sure?", a rule that looks at the move before (the ko) kept in the state, a count shown on the board, bots of its own, and problems made and proved by its own generator. `boardgames_gym/games/chess/` shows a game of moves from square to square, with a choice at the end of some, on the rules of a library. For the smallest whole games, read `tests/toys.py`: three toy games of about seventy lines each, which the tests play.

Read the [rules for changing this repository](../AGENTS.md) first. They are short.

## What a game writes

| Member | Required | What it is for |
|---|---|---|
| `name`, `piece_codes` | yes | The registry key (the folder's name); a painter for each kind of piece: `"disc:black"`, `"stone:white"`, `"letter:K"`, or `"sprite:wK"` for the picture `wK.png` of the game's `sprites` folder |
| `__init__(**rules)`, `describe()` | yes | The rule options, checked; the same options back, as plain data |
| `initial()`, `encode(state)`, `decode(text)` | yes | The start; a state as one line of text, and back |
| `to_move`, `legal_moves`, `apply`, `result` | yes | The rules. A move is a string in the game's own notation |
| `board()`, `pieces(state)` | yes | The cells and where they are; what stands on them |
| `player_names` | no | What the two players are called on the screen (`("white", "black")`) |
| `picks(state, move)` | no | The targets selected, in order, to play a move. The default is the move itself, which suits a move that is one cell |
| `confirm`, `forced`, `preview` | no | A move that asks "sure?"; a move played with no choice; the board part-way through a move |
| `question(state, move)` | no | The words a move that asks is asked with, when "pass?" does not say enough (the count a pass would leave) |
| `counted(state, move)` | no | The cells that count for a side in a way the pieces do not show (a territory's points, a dead stone), each with that side's piece code; with `move`, as they would count if that move were played |
| `chance_outcomes` | no | What is drawn, with weights, when `to_move` returns `CHANCE` |
| `menu` | no | The rules the start menu of `boardgames-play` lets a player change, each with the values to choose among |
| `evaluate(state, player)`, `bots`, `opponents`, `staircase` | no | How good a state is for a player, which the bots that look ahead rank states with; bots of the game's own; the opponents a menu offers; the opponents of the game's staircase, the weakest first ([bots.md](bots.md)) |
| `features(state)` | no | What a trial design may match positions on: counts of pieces, of legal moves ([trials.md](trials.md)) |
| `judgements`, `judge(state, judgement)` | no | Questions about a state that the rules answer with yes or no, each with its words (`"Can {side} win with one move?"`), and the answer. A trial design asks them of the positions of a bank |

## Steps

1. Make the folder `boardgames_gym/games/<name>/` with a file `__init__.py`. `games/go/__init__.py` is the example for each step below. For a short start, copy the toy game of `tests/toys.py` that is nearest to yours: `ToyDrop` for a move that is one pick, `ToyPicks` for a move of two picks and a choice, `ToyDice` for dice.
2. Name the class. Set `name` to the folder's name.
3. Write `__init__` with the rule options. Raise `ValueError` for rules the game cannot play.
4. Write `describe`. It returns the options that `__init__` takes.
5. Write the state as a frozen dataclass. Put in it everything the rules look at, the past included.
6. Write `encode` and `decode`. Give one example text in the module's docstring.
7. Write `initial`, `to_move`, `legal_moves`, `apply` and `result`.
8. Write `board`: one `Cell` for each place, with its column and its row. Choose a style.
9. Write `pieces` and `piece_codes`.
10. Add `register_env("<Name>-v0", "<name>")` at the bottom of the file.
11. Run `uv run boardgames-check <name> -k playouts`. Correct what it reports.
12. Run `uv run boardgames-check <name> --frames <folder>`. Look at the pictures.
13. Run `uv run boardgames-play --game <Name>-v0`. Play a game by hand.
14. Write `picks` if a move takes more than one selection.
15. Add tiles, zones, choices, `confirm`, `forced` or `preview` where the table below calls for them.
16. Run `uv run boardgames-check <name>`. Correct what it reports until every check passes.
17. Write `tests/test_<name>.py` for the rules: each way to win, each way to draw, each refusal.
18. Add the game's row to the table in `README.md`.
19. Run `uv run ruff check .` and `uv run pytest`.
20. Commit. End the message with `Checked:` and `Not checked:`.

## Which part of the interface for which need

| The game has | Use |
|---|---|
| A move that is one cell (a stone, a disc) | Nothing: the move's name is the cell's id |
| A move from one cell to another | `picks` returns `(from, to)` |
| A move with a decision at its end (the piece a pawn becomes) | A `Choice` on the board, last in `picks`. It is picked with an option button |
| A move that is not on the board (a pass) | A `Tile` on the board, and `confirm` if a slip would cost the game. While no choice is open, the first option button picks the first tile, and the tile shows the button's name |
| A whole column or row picked at once (a disc dropped in a column) | A `Zone` of its cells; the move's pick is the zone's id |
| A move in several hops (a multiple jump) | `picks` returns every landing in order; `preview` shows the piece on its way |
| One move reached by two orders of picks | `pick_paths` returns both |
| A turn with no choice (a pass that is the only move) | `forced` returns it; the core plays it and says so on the screen |
| Dice | `to_move` returns `CHANCE`; `chance_outcomes` gives each outcome and its weight |
| A player who moves twice in a row | `to_move` returns the same player again |
| Several pieces on one cell | `pieces` returns `Piece(code, count)` |
| A board seen from the other side by the second player | `Board(flip_for=(1,))` |
| A rule that looks at the past (a repetition) | Keep the past in the state |

## What the core draws

A game draws nothing. The core draws every game the same way, from `board()` and `pieces(state)`.

| On the screen | What it shows |
|---|---|
| A white ring | The cursor |
| A yellow square under a piece; on a board of lines, a yellow ring | What is picked so far |
| A blue tint on a cell; on a board of lines, a small ring on the stone | The move played last |
| An amber ring | The cell a problem points at |
| Amber arrows and badges | The candidates of a choice, each with the name of its button |
| A grey dot, a grey ring | With `show_targets`: a cell the picked piece can go to, a piece it can take |
| A small red cross | With `show_targets`: an empty cell that cannot be picked, on a board where most can be (a point of a Go board where no stone may be put) |
| A small piece on a cell | A cell that `counted` gives to a side: a point of its territory, a stone of the other side that is dead |
| A key on a tile | The option button that picks the tile |

The rows of `show_targets` follow from `legal_moves` and `picks`. A game writes nothing for them. In the strip, the words say whose move it is, and name the last move when it was the other side's and left no mark on the board (`white: pass. black to move`).

## Traps

- **A set has no order.** `for move in moves_set` gives another order in another process. Build lists, or sort.
- **Picks must not clash.** No two moves have the same picks, and no move's picks are the start of another's. A promotion that is optional needs a choice for each outcome, "no promotion" included.
- **A pass that is the only move is `forced`, not a tile.** A tile is for a pass the player may choose.
- **`board()` follows from the rules alone.** It is asked for once, before any state exists.
- **`pieces` returns data.** A game draws nothing.
- **A picture is a file from somewhere.** A sprite is a PNG file in the game's folder, with an entry in `PROVENANCE.toml` and an open licence (rule 6). `games/chess/sprites.py` shows how PNG files are made from SVG files.
- **The state remembers, the game object does not.** An attribute set in `__init__` and never changed is fine (a table of lines). A cache that grows as the game is played is not.
- **`apply` refuses what is not legal** with a `ValueError`. The suite tries one.
- **An episode takes every button as held when it starts.** A script that presses on the first tick sees nothing happen. Step once with no button first, as `MoveActions` does.

## Give the game problems

A game's packs are files in `boardgames_gym/games/<name>/packs/`. [problems.md](problems.md) gives the formats and the keys.

1. Write a module that makes the problems, `boardgames_gym/games/<name>/problems.py`. `games/go/problems.py` is the example.
2. Keep a problem only when its answer is proved: by the rules, by a search, or by its source.
3. Draw everything from one seed with `boardgames_gym.core.rng.Draws`. The module then writes the same files each time.
4. Give each problem its `covariates`, its `labels` and its `provenance`. Write `features(state)` for the covariates every position has: a design matches cells on them.
5. If the problems are of several kinds, list the kinds in `boardgames_gym/games/<name>/categories.toml`, and give each problem its `category` and its `stage` in its `labels` ([problems.md](problems.md#categories)).
6. Write the packs with `boardgames_gym.problems.files.save`. Give the header the `game`, its `rules` and the `licence`.
7. Add an entry for each pack file to `PROVENANCE.toml`, with its `generator` or its `source`.
8. Run `uv run boardgames-check <name> -k problems`. Correct what it reports.
9. Test that the shipped files are what the module writes, as `tests/test_go_packs.py` does.
10. If the rules can answer a question about a position (can the player to move win at once?), give it a name and its words in `judgements`, and write `judge`. Run `uv run boardgames-check <name> -k judgements`.
11. Write a design that uses the pack, and run `uv run boardgames-problems design <file>` ([trials.md](trials.md)). The report shows whether the pack's `covariates` and `labels` are enough to build cells from.

Problems from elsewhere follow rule 6 of `AGENTS.md`: use them only if their source states an open licence, and record it.
