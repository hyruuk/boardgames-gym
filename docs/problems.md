# Problems

A **problem** is a position and what counts as solving it. A **pack** is an ordered list of problems, one file. An **attempt** is one play of a problem, and one episode of the env.

Problems are for experiments as much as for practice: each attempt has the same course, counted in ticks, and a pack fixes which positions are shown and in what order. The same file is played by a person, by an agent, and by a program that decides what comes next. [trials.md](trials.md) shows how the packs of an experiment are made from a bank: cells that differ in what is studied and are alike in the rest.

## The four formats

| Format | What the participant does | Passed when |
|---|---|---|
| `play` | Plays the moves of the problem's `line` that are theirs, with the cursor. The script answers with the others | The line is played to its end |
| `choice` | Presses the option button of one of two to four candidate moves marked on the board | It is the correct candidate |
| `judge` | Answers a question about the position, yes or no, with two option buttons | The answer is the problem's |
| `locate` | Brings the cursor to a marked cell and selects | The cell is the target |

`choice` and `judge` take one press, so the time to answer does not depend on where a move is on the board, and four buttons are enough. `locate` asks nothing of the game: it has the presses of a move and no move to think of, which makes it a control for `play`.

## An attempt, tick by tick

| Phase | What is on the screen | Length |
|---|---|---|
| `fixation` | A cross | `fixation_seconds`: a number, or a `[low, high]` range a length is drawn from by the episode's seed |
| `preview` | The position, with nothing to answer yet | `preview_seconds` |
| `reply` | A move of the script being played: the problem's `setup`, then the script's answers in a `play` line | `reply_seconds` each |
| `response` | The position and what is asked. The only phase that takes input | Until the answer, or `response_seconds` (a problem's own `time_limit` comes first). Without a limit, as long as it takes |
| `feedback` | `correct`, `wrong` or `too late`; with `feedback="solution"` the right answer too; with `"none"` nothing | `feedback_seconds` |
| `rest` | The cross again | With `attempt_seconds`: what is left of that time, counted from the end of the fixation |
| `done` | | The tick the episode terminates on |

Every length is a whole number of ticks (`fps` ticks a second), and the env reads no clock. The reward is 1 on the tick the attempt is passed. A press outside the `response` phase does nothing and is counted (`early_presses`).

With `attempt_seconds`, an attempt lasts that long after its fixation whenever the answer comes, so the trials of a run each take the same time: a fast answer is followed by a longer rest. It has to hold the longest course a problem of the pack can take: the preview, `reply_seconds` for each move the script plays (the setup among them), `response_seconds` for each time the participant is asked, and the feedback. The env refuses a shorter one, and says which problem needs how long.

`on_wrong="retry"` lets a `play` or a `locate` attempt go on after a wrong move or a wrong target. `yes_option=2` puts yes on the second option button, to balance hands across participants.

## From Python

```python
import gymnasium
import boardgames_gym
from boardgames_gym.wrappers import MoveActions

env = MoveActions(gymnasium.make("CaptureGo5x5-v0", problems="capture-5x5", response_seconds=10))
observation, info = env.reset(seed=0)             # seed 0: the pack's first problem
terminated = False
while not terminated:
    answer = info["answers"][0]                   # or env.unwrapped.solution()
    observation, reward, terminated, truncated, info = env.step(answer)
print(info["problem"], info["outcome"], info["reason"])
```

`problems` is one of the game's own packs by name, a pack file by its path, or the problems themselves as a list of tables. Given as a list, the problems are part of the env's arguments, so whatever records those arguments records the exact trials.

Without `MoveActions` an action is the twelve buttons, as in a game. `env.answers()` lists what can be answered now, `env.presses(answer)` the buttons that answer it, and `env.solution()` the right answer.

## Which problem an episode plays

- `reset(seed=s)` plays the problem at place `s` of the pack's order. A reset without a seed plays the one after the last.
- `order="sequence"` plays the pack from its first problem to its last, again and again. `order="shuffle"` plays every problem once in each run of as many seeds as the pack has problems, each run in an order of its own.
- `reset(options={"problem": id_or_place})` plays the problem it names, whatever the seed.

A harness that seeds episode after episode with `seed`, `seed + 1`, and so on (NeuroimaGym does) plays a designed pack in its order when `seed` is 0, or a multiple of the pack's length.

## What is logged

`env.sample()` returns one flat record a tick. For problems it adds to a game's fields: `problem` (`PACK/ID`), `format`, `step` (how many moves of the setup and the line are played), and on the tick of an answer `chosen` (the move, `yes` or `no`, or the cell) and `rt_ticks` (ticks since the response window opened). `outcome` is `passed` or `failed`; `reason` is `solved`, `wrong_move`, `wrong_choice`, `wrong_answer`, `wrong_target` or `timeout`.

`env.provenance()` holds the pack's name, the SHA-256 of its file, its length, its order, and every length in ticks.

## Write a pack

A pack is a TOML file. Positions and moves are in the game's own notation.

```toml
[pack]
title = "Captures by hand"
game = "go"
rules = { size = 5 }
licence = "CC0-1.0"

[[problem]]
id = "chase"
position = ".X.XX/..XO./O..../..O../..... X - 0 0 0 0"
line = ["d3", "e4", "e3"]            # black leaves d4 one liberty, white runs, black takes both

[[problem]]
id = "which"
format = "choice"
position = "...../O..../X..../OXX../O.... X - 0 0 0 0"
candidates = [{ move = "b4" }, { move = "b1", correct = true }, { move = "e1" }]

[[problem]]
id = "can-take"
format = "judge"
position = "XXO../O..../X..O./....X/..... O - 0 0 0 0"
question = "Can white capture a stone with one move?"
answer = true

[[problem]]
id = "reach"
format = "locate"
position = "...../...../...../...../..... X - 0 0 0 0"
target = "e1"
```

| Key | Format | Meaning |
|---|---|---|
| `id`, `position` | all | The problem's name in its pack; the state the attempt starts from |
| `setup` | all | Moves the script plays before anything is asked: the opponent's last move |
| `line` | `play` | The moves that solve it, in order. The participant plays the ones that are theirs to choose, the script the others. The last is the participant's |
| `accept`, `any_win` | `play` | Other moves that are right for the last move; whether any move that wins the game at once is right |
| `candidates` | `choice` | Two to four moves, in the order of the option buttons; exactly one `correct` |
| `question`, `answer` | `judge` | What is asked; `true` or `false` |
| `marks` | all | Cells and tiles pointed at on the board: with a question, or where a move goes |
| `target` | `locate` | The cell or tile to bring the cursor to |
| `prompt`, `time_limit` | all | Words shown with the position; seconds to answer in |
| `base_id`, `difficulty`, `covariates`, `labels`, `provenance` | all | The problem it was made from; how hard it is; what a design may match it on; what it is about; where it comes from |

A pack whose `[pack]` table names a `game` and `rules` is refused by an env of another game or of other rules. Every problem is checked against the game when the env is made: a position that is no state of the game, or a move that is not legal where it is played, is an error then, not in the middle of a session.

Tools write packs as JSON lines (`.jsonl`, or `.jsonl.gz`): a first line `{"pack": {...}}`, then a problem a line. `boardgames_gym.problems.files.save` writes one, the same bytes each time.

## A game's own packs

A game's packs are the files of the `packs` folder beside its code. Each is named by its file's name without the ending.

Chess has a pack made from its rules, for a course's first stages, and packs made from [Lichess's puzzle database](https://database.lichess.org/#puzzles).

`basics` is this repository's own, given to the public domain (CC0-1.0): 2,496 problems made from the rules, 96 of each of 26 kinds, in the seventeen [categories](#categories) of stages 1 to 3. No puzzle is about these, since Lichess's easiest puzzle is already a mate in one. White is to move in each problem, and each question is about white, so the board is seen from white's side whatever the answer.

| Stage | Kinds of problem |
|---|---|
| 1 | For each piece: move it to the marked square, which no other move reaches; and "Can the white rook go to the marked square?", where a square it cannot reach looks as if it could (on its line behind a piece, a square its way of moving misses, for the king a square the other side attacks). Take the one black piece that can be taken, which nothing guards |
| 2 | "Is white in check?", where in the positions that are not a black piece seems to attack the king. "Is white checkmated?" and "Is it stalemate, with white to move?" after black's last move, which the script plays; where the answer is no, white has one to three moves. Mate a lone king in one move. Castle on the side named; "Can white castle kingside now?" and queenside, with the king and both rooks at home, where the noes are a piece between, a check and an attacked square in turn. Take en passant; "Can white take en passant now?" after black's last pawn move, of one square or two. Promote a pawn, to any piece |
| 3 | Which of two to four captures, none of which can be taken back, wins the most. "Does white have more material?", where in half of the positions the side with more pieces has less material. Which capture is safe, when the others can be taken back by a piece worth less |

Every judgement has as many yes as no. Each problem has its category, its stage, its pool and its kind (`labels`), and what a design may match it on (`covariates`). The file is what `python -m boardgames_gym.games.chess.basics` writes from its seed, in a few seconds; python-chess gives every answer.

The other packs come from Lichess's database, which Lichess makes from its players' games, rates by how the people who try each puzzle do, and gives to the public domain (CC0):

| Pack | Problems |
|---|---|
| `core` | 66,740 puzzles to play: up to 150 of each of sixty [categories](#categories) in each of ten bands of ratings from 600 to 2600. The bank that the course and the trial designs draw from |
| `mate-in-1`, `tactics-easy`, `tactics-medium`, `tactics-hard` | 300 puzzles to play each: mates in one; every theme, rated under 1200, 1200 to 1800, and 1800 or more |
| `mate-in-1-choice` | 300 choices: the one mating move among three moves that do not mate, checks first, then captures. `checks_offered` says how many of the four moves give check |
| `mate-in-1-judge` | 300 judgements, "Can the side to move give checkmate with one move?": 150 positions where it can and 150 where it cannot, paired by how many pieces are on the board. Of those where it cannot, 75 are mates in two, which look like mates in one, and 75 are other tactics |
| `cursor` | 100 `locate` problems on the positions of puzzles |

Each puzzle keeps its Lichess id, rating, rating deviation and number of attempts (`difficulty`), its category and its themes (`labels`), and what a design may match it on (`covariates`: pieces on the board, legal moves, material, side to move, moves in the solution, whether the first one captures or checks). As on Lichess, a position starts one move before the puzzle, with the opponent's move played first, and any move that mates at once is right. Only puzzles tried at least 1,000 times, with a popularity of 80 or more and a settled rating, are taken. No puzzle of the smaller packs is in `core`.

The files are what `python -m boardgames_gym.games.chess.problems lichess_db_puzzle.csv.zst` writes from the copy of the database whose SHA-256 each pack's header gives (`source_sha256`); python-chess checks every position and plays every solution. Lichess replaces its file every month, so that copy, the file of 1 December 2026, is kept as a [release of this repository](https://github.com/hyruuk/boardgames-gym/releases/tag/lichess-puzzles-2026-12-01). The command needs the `zstd` command to read it.

Go's packs are made by this repository from games played at random, more often where stones meet, and each answer is proved by the rules. They are given to the public domain (CC0-1.0). There are five for each board of 5, 7 and 9 lines, named with the size:

| Pack | Problems |
|---|---|
| `core-7x7` | The bank, 500 to play: 200 captures with one move (`capture-1`: exactly one move captures), 150 ways out of an atari (`escape-1`: the one move that leaves the other side nothing to capture), 150 captures in two (`capture-2`: the one move that leads to a capture whatever the answer; the script answers on the last liberty) |
| `capture-7x7` | 150 captures with one move, to play |
| `capture-choice-7x7` | 150 choices: the move that captures among three that take nothing, the ones that give an atari first (`ataris_offered` counts them) |
| `capture-judge-7x7` | 150 judgements, "Can black capture a stone with one move?": 75 positions where it can and 75 where it cannot, in pairs with as many stones; where it cannot, a chain has two liberties left |
| `cursor-7x7` | 50 `locate` problems |

A pack names its board's size and no other rule, and its positions start with nothing captured, so the 7 by 7 packs are for `CaptureGo-v0` and for `Go-v0` made with `size=7` alike; `Go-v0` as it is plays the 9 by 9 packs. Each problem has the stones on the board, the points that can be played, who moves, the chains in atari of each side (`covariates`), and how many stones its solution captures (`target`). No position is in two packs. The files are what `python -m boardgames_gym.games.go.problems` writes from its seed.

## Categories

A bank says what each of its problems is about: the problem's `labels` name one `category`, and the `stage` of the course that teaches it. A game lists its categories in `categories.toml`, beside its code:

```toml
[[category]]
id = "tactics.fork"
stage = 4
title = "The fork"
teaches = ["One piece attacks two at once.", "The other side can save only one."]
themes = ["fork"]
```

`teaches` holds the sentences of the category's lesson, and `format` how its problems are mostly answered (`play` when it is not given). `themes` is a key of chess's own: the Lichess themes that put a puzzle in the category. A puzzle takes the first category of the file that has one of its themes, so the narrow ones come first: a smothered mate in two is a smothered mate, and a fork in a rook endgame is a fork. A puzzle keeps the theme by which it fitted (`theme`) and every theme Lichess gives it (`themes`). The categories of the rules have no themes: `basics` holds their problems.

Chess has seventy-seven categories:

| Stage | Categories |
|---|---|
| 1 | The rook, the bishop, the queen, the king, the knight, the pawn; taking a piece |
| 2 | Check, checkmate, stalemate, mating a lone king, castling, en passant, promoting a pawn; mate in one |
| 3 | What the pieces are worth, counting material, a safe capture; the hanging piece |
| 4 | The fork, the pin, the skewer, the discovered attack, the discovered check, the double check |
| 5 | The back-rank mate, the smothered mate and seventeen more mates with a name; mate in two, mate in three |
| 6 | Taking the defender, deflection, attraction, interference, clearance, the move in between, the x-ray, the trapped piece, the sacrifice |
| 7 | Pawn, knight, bishop, rook and queen endgames, endgames of queen and rook, promotion, the pawn far up the board, zugzwang, the underpromotion |
| 8 | The attack on the short side, on the long side and on f7, the exposed king, the quiet move, the defensive move, tactics in the opening, taking en passant, castling |
| 9 | Mate in four, mate in five or more, and calculation: the puzzles that have no theme with a name |

A problem of the bank is also in one pool (`labels.pool`), which follows from its id alone:

| Pool | Share | What it is for |
|---|---|---|
| `teach` | a sixth | The course |
| `more` | a third | Practice beside the course |
| `test` | half | Trials: a design that takes `pool = "test"` shows no participant a problem they have practised ([trials.md](trials.md)) |

```bash
boardgames-problems categories chess            # each category, with its problems in each pool
boardgames-problems categories chess --words    # and the sentences that teach it
```

## See and prove packs

```bash
boardgames-problems list                              # every env's packs, with their counts
boardgames-problems show CaptureGo-v0 capture-7x7     # a pack's header and what it holds
boardgames-problems show CaptureGo-v0 capture-7x7 capture-1-001
boardgames-problems check CaptureGo-v0                # prove every problem of its packs
boardgames-problems check Go-v0 my-pack.toml          # or of a pack of your own
boardgames-problems design my-design.toml             # packs of trials by design: trials.md
```

`check` plays every problem three ways: its solution has to pass it, doing nothing has to fail it, and a wrong answer has to fail it. `uv run boardgames-check <game> -k problems` does the same for 60 problems spread over each of a game's packs.

## Programs

A program says which problems to play, in what order, and what follows each attempt; a run is where a player or an agent is in one.

```python
from boardgames_gym.problems.program import Program, Run

run = Run(Program(passes=2, attempts=5, on_fail="retry", rounds=2, shuffle=True, seed=7),
          env.unwrapped.pack)
while not run.finished:
    observation, info = env.reset(seed=run.seed, options={"problem": run.current})
    ...                                        # play the attempt
    run.record(info["outcome"], info["reason"])
state = run.state()                            # plain data: json.dumps(state)
run = Run.resume(state, env.unwrapped.pack)    # later, in another process
```
