# Trials by design

An experiment compares conditions. A **design** says what they are, and `boardgames-problems design` takes from a bank the problems that make them: so many in each cell, alike from cell to cell in what the experiment does not vary, none that the participant has had before, dealt to runs and put in an order. It writes one pack a run, and a report of how the cells compare.

The same design and the same bank give the same packs on every computer.

## A design

```toml
[design]
env = "Chess-v0"
bank = "core"
seed = 1
per_cell = 12             # trials in each cell, in the two runs together
runs = 2
longest_streak = 3        # at most three trials of one cell in a row
controls = 4              # locate trials a run: the presses of a move, and no chess

[filter]
pool = "test"             # the half of the bank that no course teaches with
moves = 2                 # the participant plays two moves

[[factor]]
name = "category"
levels = { fork = { category = "tactics.fork" }, pin = { category = "tactics.pin" } }

[[factor]]
name = "difficulty"
levels = { easy = { rating = { min = 900, max = 1300 } }, hard = { rating = { min = 1500, max = 1900 } } }

[match]
same = ["white"]                          # as many positions with white to move in every cell
close = { pieces = 0.2, legal = 0.2 }     # pieces on the board, and legal moves
```

The two factors are crossed into four cells: `fork/easy`, `fork/hard`, `pin/easy`, `pin/hard`. Each gets twelve puzzles from the pool of chess's `core` bank that is kept for trials, six a run.

| Key | Meaning |
|---|---|
| `env` | The env the trials are for. `rules = { ... }` changes rules of its game |
| `bank` | The pack the problems are taken from: one of the game's own by name, or a file, from the design's folder |
| `seed` | What every draw follows from. Another seed gives other trials that meet the same design |
| `per_cell`, `runs` | Trials in each cell, in all the runs together; how many packs they are dealt to. Each run gets as many of each cell |
| `longest_streak` | The most trials of one cell that follow each other in a run. Without it the order is drawn freely |
| `controls` | `locate` trials a run, on positions the design does not use, from every cell in turn |
| `judge` | One of the game's judgements, asked of each position in place of the problem itself (see below) |
| `[filter]` | Conditions a problem meets to be taken at all |
| `[[factor]]` | Something the experiment varies: a `name`, and `levels`, each with the conditions a problem of that level meets. A problem that fits no level of a factor, or two, is left out |
| `[match]` | What the cells are alike in: `same` and `close` |
| `[exclude]` | `packs`: files, or patterns of files, whose problems are left out |

## Conditions

A condition names something a problem has and says what it has to be.

| Written | A problem meets it when |
|---|---|
| `moves = 2` | It has that value |
| `category = ["mate.in-1", "mate.in-2"]` | It has one of the values |
| `rating = { min = 900, max = 1300 }` | Its number is in the range, the ends included. `min` or `max` can be left out |

What can be named: `format`, `answer` (of a `judge` problem), and every entry of a problem's `difficulty`, `covariates` and `labels`. Where the problem has a list, as chess puzzles have for `themes`, one item of the list has to fit. `boardgames-problems show Chess-v0 core <id>` shows what one problem has.

Two labels are worth a place in most designs. `category` says what a problem is about: each problem of a bank has one, and `boardgames-problems categories chess` lists them ([problems.md](problems.md#categories)). `pool` says what a problem is kept for. With `pool = "test"` a design takes only the half of the bank that no course teaches with and no practice pack shows, so a trial is new to every participant, whatever they have practised. A design that takes from another pool of such a bank is told so in its report.

## What the cells are alike in

`same` lists things that every cell has as many of. With `same = ["white"]`, each cell has the same number of positions with white to move. The number follows from the bank: each value gets its share of what the scarcest cell has of it.

`close` gives numbers a limit: how far apart the means of two cells may be, in standard deviations of all the problems that fit the design. The builder draws each cell's trials, then exchanges trials for others of the same cell until every limit holds. As a guide from studies that match groups, a difference under 0.1 is usually called negligible, and one under 0.25 acceptable.

When a design cannot be met, the command stops and says what is short: the cells with too few problems, or the numbers that stay too far apart and the means it reached. Then ask for fewer trials a cell, allow more, or filter less.

A factor and `close` do not go together on one number: cells made to differ in rating cannot have close ratings.

## Judgements and controls

A game can answer some questions about a position by its rules alone. With `judge = "mate_in_1"`, each problem of the bank becomes a yes or no question about its position, and `answer` can be named like anything else a problem has:

```toml
[design]
env = "Chess-v0"
bank = "core"
judge = "mate_in_1"
per_cell = 20
runs = 2

[filter]
pool = "test"
category = ["mate.in-1", "mate.in-2"]

[[factor]]
name = "answer"
levels = { yes = { answer = true }, no = { answer = false } }

[match]
close = { pieces = 0.15, legal = 0.15, material = 0.15 }
```

Here the positions where the answer is no are mates in two, which look like mates in one.

| Game | Judgement | Asked as |
|---|---|---|
| chess | `mate_in_1` | Can white give checkmate with one move? |
| chess | `check` | Is white in check? |
| chess | `checkmate` | Is white checkmated? |
| chess | `stalemate` | Is it stalemate, with white to move? |
| chess | `castle_short`, `castle_long` | Can white castle kingside now? Can white castle queenside now? |
| chess | `en_passant` | Can white take en passant now? |
| Go | `capture_in_1` | Can black capture a stone with one move? |
| Go | `atari` | Can a stone of black be captured with one move? |

`checkmate` and `stalemate` are about the position as it stands. In a puzzle the side to move still has a move, so both answers are no there; the positions of chess's `basics` pack are made so that half the answers are yes.

A control is a `locate` trial: a cell is marked, and the participant brings the cursor to it and selects. It has the look of the other trials and the presses of a move, and nothing of the game to think about. Its cell is `control`.

A bank of `choice` problems gives choices. In every run and every cell, each option button is the right one as often as the others.

## A participant's next session

A problem seen once is not the same problem the second time. `[exclude]` names the packs a participant has had, and none of their problems is taken again, whatever its format:

```toml
[exclude]
packs = ["sub-01/ses-*/*.jsonl"]
```

The patterns start from the design's folder. `--exclude` on the command line adds patterns for one call, from the folder the command is run in.

## Make the packs

1. Write the design in a TOML file.
2. Run `boardgames-problems design my-design.toml`.
3. Read the report. Make sure that each cell has the trials asked for and that the cells are as close as the experiment needs.
4. Run `boardgames-problems design my-design.toml --out sub-01/ses-01`. The command writes `my-design-run-1.jsonl` and the other runs, and the report as `my-design.md`.
5. Run `boardgames-problems check Chess-v0 sub-01/ses-01/my-design-run-1.jsonl` for each run. The command plays every trial and proves its answer.
6. Run `boardgames-play --experiment --game Chess-v0 --problems sub-01/ses-01/my-design-run-1.jsonl` and do the run yourself.
7. Keep the design, the packs and the report with the data of the session.

For another participant, give another seed: `--seed 2`.

## What a pack of a design holds

A run's pack is played in its order: `reset(seed=0)` plays its first trial, `seed=1` the second ([problems.md](problems.md)).

Each trial keeps what its problem had (rating, covariates, themes), and adds to its `labels` the `cell` it is of and its `levels`, one for each factor. The pack's header has a `design` table: the design's name and the hash of its file, the seed, the bank and its hash, the run, and the version of this package.

## From Python

```python
from boardgames_gym.problems import design

built = design.build(design.read("docs/designs/chess-fork-pin.toml"))
for pack in built.packs:
    print(pack.name, [problem.labels["cell"] for problem in pack.problems][:6])
print(built.balance["spread"])                 # how far apart the cells are, at most
```

`design.write(built, folder)` writes the packs and the report. `docs/designs/` has this design, the judgement above, and one for capture-go (a capture with one move against a capture in two).
