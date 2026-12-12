# Bots

A bot is a player that is not the participant. In a game the participant plays against one, named by its spec: `gymnasium.make("ConnectFour-v0", opponent="alphabeta?depth=4")`.

A spec is `id`, or `id?option=value&option=value`. It is checked when the env is made, so a wrong one never fails in the middle of a game.

## The bots that play any game

| Spec | What it does | Needs |
|---|---|---|
| `random` | Plays any legal move | Nothing |
| `greedy` | Looks one move ahead: wins at once when it can, else plays the move that leaves the best state | The game's `evaluate`, or it only sees wins |
| `alphabeta?depth=N` | Looks `N` moves ahead (2 by default), each side playing its best | The same |
| `mcts?playouts=N` | Plays `N` games out at random (50 by default), more of them down the moves that go well, and plays the move it tried most. With `plies=M` it plays each game out for `M` moves at most, and the game's `evaluate` says how it stands then | Nothing |

All four are for games of two players in which one side's gain is the other's loss, with or without dice.

How they do against each other, over 20 games of Connect Four, each bot starting half of them:

| Match | Wins | Time a move |
|---|---|---|
| `greedy` against `random` | 20 to 0 | 0.3 ms |
| `alphabeta?depth=2` against `random` | 20 to 0 | 2 ms |
| `alphabeta?depth=4` against `greedy` | 17 to 3 | 50 ms |
| `mcts?playouts=100` against `random` | 20 to 0 | 60 ms |
| `alphabeta?depth=4` against `mcts?playouts=100` | 17 to 3 | 50 ms |

In chess, `alphabeta` counts pieces and nothing else. At depth 2 it answers in 0.02 to 0.12 s, at depth 3 in 0.06 to 1.2 s, and it plays like a beginner who never leaves a piece to be taken for free. A game of chess played out at random is long, and a draw nearly every time, so chess's own `mcts` plays each game out for 8 moves (`plies=8`) and counts the pieces then: 0.1 s a move with 200 playouts, 0.5 s with 1000. Opponents for stronger players need a chess engine, which this package does not drive yet.

## When a bot's move is played

The participant plays; `reply_seconds` later, counted in ticks, the bot's move is played. A bot that searches (`alphabeta`, `mcts`) is asked for its move in a process of its own the moment the participant has played, so the ticks in between are on time. If its answer is not there when the move is due, that one tick waits for it.

A window must not wait: `env.thinking()` says whether the next `step` would, and what steps the env can hold its ticks until it does not. `boardgames-play` does, and shows that the opponent is thinking. An experiment has a frame to show at each tick, so it takes a bot that answers within `reply_seconds`.

A bot's move follows from the state and a seed alone, and the seed from the episode's seed and the move's number. So the same episode seed and the same actions give the same game, in another process and on another computer, whether the answer came early or late: an episode replays from its seed and its actions (`env.provenance()["replay"]`).

## A game's own bots, and how good a state is

A game says how good a state is for a player with `evaluate(state, player)`. `greedy` and `alphabeta` rank states with it. k in a row counts the stretches still open to each side; chess counts pieces.

A game brings bots of its own in `bots`, by name, each a function of the game and the spec's options that returns a bot. A game's bot comes before a general one of the same name.

## Write a bot

A bot is an object with one method:

```python
class FirstMove:
    """Plays the first legal move."""

    def choose(self, game, state, seed):
        return game.legal_moves(state)[0]
```

- It returns one of `game.legal_moves(state)`.
- Whatever it draws, it draws from `seed` (`boardgames_gym.core.rng.Draws(seed)`), and it keeps nothing from one call to the next. The same state and seed then give the same move everywhere.
- It reads no clock. A search is bounded by its depth or its count, never by seconds.
- If it can take longer than a tick, it says so with `slow = True`, and the env asks it from another process.
