# boardgames-gym

Classical board games as [Gymnasium](https://gymnasium.farama.org) envs, played with buttons: by a person holding a small controller, and by an agent, in the same env. Each game is played against a bot, tick by tick, with no clock but the ticks, so an episode replays exactly from its seed and its actions.

It is made for experiments in which people play in a scanner, and it is the board-game engine of [NeuroimaGym](https://github.com/tomov/fmri-gym).

## Status

Early. What is here now:

| Game | Env ids | Packs of problems |
|---|---|---|
| k in a row | `TicTacToe-v0`, `FourInARow-v0` (4 by 9), `ConnectFour-v0`, `Gomoku-v0` | `tictactoe`, `fourinarow`, `connectfour` |
| Chess (the rules of [python-chess](https://github.com/niklasf/python-chess)) | `Chess-v0` | none yet |

Each env plays whole games against a bot, or attempts at problems, one an episode: a position, something to answer (a move, one of a few candidate moves, yes or no), a time limit. [docs/problems.md](docs/problems.md) is the reference.

Go and checkers come next, with large banks of problems for chess and Go, the tools to build controlled trials from them, and engines as stronger opponents.

## Use it from Python

```python
import gymnasium
import boardgames_gym  # registers the envs

env = gymnasium.make("ConnectFour-v0", render_mode="rgb_array", opponent="random")
observation, info = env.reset(seed=0)
terminated = False
while not terminated:
    observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
print(info["outcome"], info["reason"])
```

Problems are played the same way: `gymnasium.make("ConnectFour-v0", problems="connectfour", response_seconds=10)`, and `reset(seed=s)` plays the pack's problem at place `s`.

The opponent is `random`, `greedy`, `alphabeta?depth=N` or `mcts?playouts=N`: [docs/bots.md](docs/bots.md).

An action is twelve buttons, each held or not during the tick:

| Index | Button | What a press does |
|---|---|---|
| 0-3 | up, down, left, right | Moves the cursor; a held direction repeats |
| 4 | select | Picks what the cursor is on; the last pick of a move plays it |
| 5 | back | Takes the last pick back |
| 6, 7 | previous, next | Jumps to the target before or after, among those that can be picked now |
| 8-11 | option 1-4 | Picks a choice that has no place on the board |

## Add a game

A game is one folder under `boardgames_gym/games/`. `games/kinarow` is the whole of what a game has to say; [docs/add-a-game.md](docs/add-a-game.md) gives the steps, and `uv run boardgames-check <game>` says when it is done. [AGENTS.md](AGENTS.md) holds the rules for people and coding agents who change this repository.

## Development

```bash
uv sync
uv run pytest
uv run ruff check .
```

## Licence

GPL-3.0-or-later ([LICENSE](LICENSE)). Everything shipped here is free to redistribute; [PROVENANCE.toml](PROVENANCE.toml) names the source and the licence of each file that came from elsewhere.
