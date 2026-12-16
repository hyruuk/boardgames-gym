# boardgames-gym

Chess and Go as [Gymnasium](https://gymnasium.farama.org) envs, played with buttons: by a person holding a small controller, and by an agent, in the same env. Each game is played against a bot, tick by tick, with no clock but the ticks, so an episode replays exactly from its seed and its actions.

It is made for experiments in which people play in a scanner, and it is the board-game engine of [NeuroimaGym](https://github.com/tomov/fmri-gym).

## Play

```bash
uvx --from https://github.com/hyruuk/boardgames-gym/archive/main.zip boardgames-play
```

Or, in a checkout of this repository, `uv run boardgames-play`. It needs [uv](https://docs.astral.sh/uv/) and nothing else.

The start menu chooses the game and its rules, then a game against a bot (which one, and your side) or the problems of a pack (their order, a time limit, what follows a fail). It remembers what you chose. The window plays the same env that the code below steps: your keys hold its twelve buttons, and nothing else touches the game.

| Button | Keyboard | Controller |
|---|---|---|
| cursor | arrows, or W A S D | left stick, or the D-pad |
| select | Space, or Enter | A |
| back | Backspace | B, or Back |
| previous / next | Q / E, or , / . | the two shoulder buttons |
| options 1 to 4 | 1 2 3 4 | A B X Y, while they are shown |
| pause, and the keys | Esc | Start |

With problems, N and P go to the next and the previous one, and R starts the attempt over. F11 switches between a window and the whole screen.

```bash
boardgames-play --list                                    # the games, their packs, the opponents
boardgames-play --game Chess-v0 --opponent "stockfish?elo=1500" --side black
boardgames-play --game Chess-v0 --problems mate-in-1 --response-seconds 30
boardgames-play --game Go-v0 --rule size=13 --opponent "mcts?playouts=300"
```

`--experiment` plays what the flags say and nothing else: no menu, no settings read or kept, problems once through in their order with no key to skip one, and `--results FILE` writes each attempt's outcome.

## Status

Early. What is here now:

| Game | Env ids | Packs of problems |
|---|---|---|
| Chess (the rules of [python-chess](https://github.com/niklasf/python-chess)) | `Chess-v0` | `basics` (2,496 problems made from the rules: how the pieces move, check, mate and stalemate, castling, en passant, promotion, what the pieces are worth), `core` (66,740 rated puzzles from [Lichess](https://database.lichess.org/#puzzles), in sixty categories), `mate-in-1`, `mate-in-1-choice`, `mate-in-1-judge`, `tactics-easy`, `tactics-medium`, `tactics-hard`, `cursor` |
| Go, by rules of its own: a simple ko, a pass, and a count by area once the dead stones are taken off; and capture-go, which the first capture wins | `Go-v0` (9 by 9), `CaptureGo-v0` (7 by 7), `CaptureGo5x5-v0`; `size` gives another board, up to 19 by 19 | for boards of 5, 7 and 9 lines: `core-7x7` (500 to play: a capture with one move, a way out of atari, a capture in two), `capture-7x7`, `capture-choice-7x7`, `capture-judge-7x7`, `cursor-7x7` |

Each env plays whole games against a bot, or attempts at problems, one an episode: a position, something to answer (a move, one of a few candidate moves, yes or no), a time limit. [docs/problems.md](docs/problems.md) is the reference.

For an experiment, `boardgames-problems design` takes trials from a bank: so many in each cell of a design, the cells alike in what the experiment does not vary, none that the participant has had before, dealt to runs. [docs/trials.md](docs/trials.md) shows how.

## Use it from Python

```python
import gymnasium
import boardgames_gym  # registers the envs

env = gymnasium.make("CaptureGo5x5-v0", render_mode="rgb_array", opponent="random")
observation, info = env.reset(seed=0)
terminated = False
while not terminated:
    observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
print(info["outcome"], info["reason"])
```

Problems are played the same way: `gymnasium.make("Chess-v0", problems="mate-in-1", response_seconds=30)`, and `reset(seed=s)` plays the pack's problem at place `s`.

The opponent is `random`, `greedy`, `alphabeta?depth=N` or `mcts?playouts=N`. Go has a `greedy` and an `mcts` of its own, which pass and count. On a computer that has the engine, chess also has `stockfish?elo=N`, from 0 to 3000 Elo ([Stockfish](https://stockfishchess.org)), and Go has `katago?rank=R`, which plays as people from 20 kyu to 9 dan play ([KataGo](https://github.com/lightvector/KataGo)): [docs/bots.md](docs/bots.md).

An episode can hold several games (`games=5`, or `games=None` for no end). Chess's `adaptive` opponent needs no level: it rates each of the participant's moves with Stockfish and plays as well as the participant does, from the first game on, and it keeps what it learnt from one game of the episode to the next. With `staircase=[...]` in place of `opponent`, the results choose the opponent instead: a step up a list of bots after a game won, a step down after a game lost. `boardgames-play --game Chess-v0 --opponent adaptive` and `--opponent staircase` play them.

An action is twelve buttons, each held or not during the tick:

| Index | Button | What a press does |
|---|---|---|
| 0-3 | up, down, left, right | Moves the cursor; a held direction repeats |
| 4 | select | Picks what the cursor is on; the last pick of a move plays it |
| 5 | back | Takes the last pick back |
| 6, 7 | previous, next | Jumps to the target before or after, among those that can be picked now |
| 8-11 | option 1-4 | Picks a choice that has no place on the board (the piece a pawn becomes); when no choice is open, a tile (a pass) |

## Add a game

Chess and Go are the games of this package. A game is one folder under `boardgames_gym/games/`, and the interface is there for another: `games/go` is a whole example, `tests/toys.py` has three small ones; [docs/add-a-game.md](docs/add-a-game.md) gives the steps, and `uv run boardgames-check <game>` says when it is done. [AGENTS.md](AGENTS.md) holds the rules for people and coding agents who change this repository.

## Development

```bash
uv sync
uv run pytest
uv run ruff check .
```

## Licence

GPL-3.0-or-later ([LICENSE](LICENSE)). Everything shipped here is free to redistribute; [PROVENANCE.toml](PROVENANCE.toml) names the source and the licence of each file that came from elsewhere.
