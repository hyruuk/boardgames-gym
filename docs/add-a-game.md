# Add a game

A game is one folder, `boardgames_gym/games/<name>/`, with one class. The core gives it everything else: the env and its twelve buttons, the cursor, the frames, a bot that plays at random, savestates, and the checks that say when it is done. `boardgames_gym/games/kinarow/` is the example to copy: about 140 lines give tic-tac-toe, gomoku, four-in-a-row and Connect Four.

Read the [rules for changing this repository](../AGENTS.md) first. They are short.

## What a game writes

| Member | Required | What it is for |
|---|---|---|
| `name`, `piece_codes` | yes | The registry key (the folder's name); a painter for each kind of piece (`"disc:black"`, `"stone:white"`, `"letter:K"`) |
| `__init__(**rules)`, `describe()` | yes | The rule options, checked; the same options back, as plain data |
| `initial()`, `encode(state)`, `decode(text)` | yes | The start; a state as one line of text, and back |
| `to_move`, `legal_moves`, `apply`, `result` | yes | The rules. A move is a string in the game's own notation |
| `board()`, `pieces(state)` | yes | The cells and where they are; what stands on them |
| `player_names` | no | What the two players are called on the screen (`("white", "black")`) |
| `picks(state, move)` | no | The targets selected, in order, to play a move. The default is the move itself, which suits a move that is one cell |
| `confirm`, `forced`, `preview` | no | A move that asks "sure?"; a move played with no choice; the board part-way through a move |
| `chance_outcomes` | no | What is drawn, with weights, when `to_move` returns `CHANCE` |

## Steps

1. Copy `boardgames_gym/games/kinarow/` to `boardgames_gym/games/<name>/`.
2. Rename the class. Set `name` to the folder's name.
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
13. Write `picks` if a move takes more than one selection.
14. Add tiles, zones, choices, `confirm`, `forced` or `preview` where the table below calls for them.
15. Run `uv run boardgames-check <name>`. Correct what it reports until every check passes.
16. Write `tests/test_<name>.py` for the rules: each way to win, each way to draw, each refusal.
17. Add the game's row to the table in `README.md`.
18. Run `uv run ruff check .` and `uv run pytest`.
19. Commit. End the message with `Checked:` and `Not checked:`.

## Which part of the interface for which need

| The game has | Use |
|---|---|
| A move that is one cell (a stone, a disc) | Nothing: the move's name is the cell's id |
| A move from one cell to another | `picks` returns `(from, to)` |
| A move with a decision at its end (the piece a pawn becomes) | A `Choice` on the board, last in `picks`. It is picked with an option button |
| A move that is not on the board (a pass) | A `Tile` on the board, and `confirm` if a slip would cost the game |
| A whole column or row picked at once (a disc dropped in a column) | A `Zone` of its cells; the move's pick is the zone's id |
| A move in several hops (a multiple jump) | `picks` returns every landing in order; `preview` shows the piece on its way |
| One move reached by two orders of picks | `pick_paths` returns both |
| A turn with no choice (a pass that is the only move) | `forced` returns it; the core plays it and says so on the screen |
| Dice | `to_move` returns `CHANCE`; `chance_outcomes` gives each outcome and its weight |
| A player who moves twice in a row | `to_move` returns the same player again |
| Several pieces on one cell | `pieces` returns `Piece(code, count)` |
| A board seen from the other side by the second player | `Board(flip_for=(1,))` |
| A rule that looks at the past (a repetition) | Keep the past in the state |

## Traps

- **A set has no order.** `for move in moves_set` gives another order in another process. Build lists, or sort.
- **Picks must not clash.** No two moves have the same picks, and no move's picks are the start of another's. A promotion that is optional needs a choice for each outcome, "no promotion" included.
- **A pass that is the only move is `forced`, not a tile.** A tile is for a pass the player may choose.
- **`board()` follows from the rules alone.** It is asked for once, before any state exists.
- **`pieces` returns data.** A game draws nothing.
- **The state remembers, the game object does not.** An attribute set in `__init__` and never changed is fine (a table of lines). A cache that grows as the game is played is not.
- **`apply` refuses what is not legal** with a `ValueError`. The suite tries one.
- **An episode takes every button as held when it starts.** A script that presses on the first tick sees nothing happen. Step once with no button first, as `MoveActions` does.

## What comes with later versions

Problems (a position, a goal, a time limit, one attempt an episode) with their packs and the tools to build controlled trials from them, bots that search, and a play window. This guide will give their steps when they are here.
