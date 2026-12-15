# Bots

A bot is a player that is not the participant. In a game the participant plays against one, named by its spec: `gymnasium.make("Chess-v0", opponent="alphabeta?depth=2")`.

A spec is `id`, or `id?option=value&option=value`. It is checked when the env is made, so a wrong one never fails in the middle of a game.

## The bots that play any game

| Spec | What it does | Needs |
|---|---|---|
| `random` | Plays any legal move | Nothing |
| `greedy` | Looks one move ahead: wins at once when it can, else plays the move that leaves the best state | The game's `evaluate`, or it only sees wins |
| `alphabeta?depth=N` | Looks `N` moves ahead (2 by default), each side playing its best | The same |
| `mcts?playouts=N` | Plays `N` games out at random (50 by default), more of them down the moves that go well, and plays the move it tried most. With `plies=M` it plays each game out for `M` moves at most, and the game's `evaluate` says how it stands then | Nothing |

All four are for games of two players in which one side's gain is the other's loss, with or without dice.

In chess, `alphabeta` counts pieces and nothing else. At depth 2 it answers in 0.02 to 0.12 s, at depth 3 in 0.06 to 1.2 s, and it plays like a beginner who never leaves a piece to be taken for free. A game of chess played out at random is long, and a draw nearly every time, so chess's own `mcts` plays each game out for 8 moves (`plies=8`) and counts the pieces then: 0.1 s a move with 200 playouts, 0.5 s with 1000. These play like beginners. An opponent of a given strength is Stockfish, below.

## Stockfish, at a strength in Elo

`stockfish?elo=N` plays chess with [Stockfish](https://stockfishchess.org), from 0 to 3000 Elo. Stockfish is free software (GPL), and it is not part of this package: install it, and the bot runs the `stockfish` program it finds.

1. Install Stockfish: `brew install stockfish` on macOS, `apt install stockfish` on Debian and Ubuntu, or a download from [stockfishchess.org](https://stockfishchess.org/download).
2. If the program is not where programs are found, put its path in the variable `BOARDGAMES_STOCKFISH`.
3. Make the env: `gymnasium.make("Chess-v0", opponent="stockfish?elo=1500")`.

| Strength | How it plays | Time a move |
|---|---|---|
| 1320 to 3000 | By the rule of Stockfish's own strength setting (`UCI_Elo`): a search to a depth that grows with the strength (1 at 1320, 5 at 2000, 14 at 3000), four lines kept, and one of them taken by a draw that favours the better lines the more the stronger the level | 15 ms at 1320, 30 ms at 2400, 0.1 to 0.4 s at 2800, 0.4 to 1.3 s at 3000 |
| 100 to 1320 | Stockfish looks one move deep at every legal move, and a move is drawn, the more likely the better it scores. The weaker the level, the less the scores count; a mate in one is always played | 12 ms |
| Under 100 | The same, with a part of the moves played at random: a third of them at 0 | 12 ms |

The scale is Stockfish's: its developers anchored its setting on the ratings of chess engines at blitz (CCRL), from 1320 to 3190. Under 1320 this package measured its own levels in matches between neighbours, 400 games a pair, down from the 1320 of Stockfish's rule: `python -m boardgames_gym.games.chess.calibrate` plays them again. A player that moves at random is about 240 under zero on that scale. So a strength is an engine's rating, measured against engines: a person rated 1500 at a club can find `stockfish?elo=1500` easier or harder than a person of that rating.

Stockfish draws its weaker moves from the clock. This bot follows the same rule and draws from its seed, with one thread and a search that starts from nothing each time: the same position and seed give the same move, as long as the program is the same. Against Stockfish's own setting it scored 0.48, 0.51 and 0.45 over 400 games at 1320, 1700 and 2100, as two players of one strength do. `env.provenance()["opponent"]["program"]` gives the program's name and the hash of its file, so that a replay can check that it runs the same one.

At 2800 and over a move can take longer than `reply_seconds`. An experiment that shows a frame at each tick takes a strength that answers in time.

## An opponent that adapts to the participant

`adaptive` is a chess opponent that needs no level. It rates each of the participant's moves with Stockfish and plays as well as the participant does. In an episode of several games it keeps what it has learnt, so the next game starts at the participant's level.

```python
env = gymnasium.make("Chess-v0", opponent="adaptive", games=None, side="white")
```

### Where the design comes from

The design is the dynamic difficulty adaptation of Bontchev and Ivanov, [Dynamic adaptation of difficulty in chess](https://doi.org/10.1109/IS61756.2024.10705231) (2024 IEEE 12th International Conference on Intelligent Systems). At each move their system does four things:

1. Stockfish scores every legal move of the position.
2. The player's move is rated against those scores.
3. A rating of the player is updated.
4. The system plays a move of that rating, with some chance in the choice.

At the start of a game, when it knows little of the player, their system leans on a neutral choice, and it relies on the rating more with each move. `adaptive` does the same four things at each move. It starts from a rating around 1000 Elo, follows the participant's moves more with each one, and keeps the rating from one game to the next.

### Where it differs, and why

Two formulas are not theirs.

| | Bontchev and Ivanov | `adaptive` |
|---|---|---|
| How a move is rated | By its accuracy: where its score lies between the worst and the best move of the position, from 0 to 1 | By how likely it is for a player of each sharpness. A move's worth is the share of the points it leaves its mover, from Stockfish's score, and a player of sharpness `s` is taken to draw a move with a weight of `exp(s × worth)` |
| The rating | The running mean of the accuracies, in which the latest move weighs as much as 2 to 10 moves | The sharpness that the participant's moves speak for, weighed with a prior around the start; older moves weigh less |
| The opponent's move | The move whose score is nearest to the score that lies at the rating between its worst and its best move, and nearer to an even score early on | A move drawn with the participant's sharpness. In a position it is winning, it goes by Stockfish's score itself |

The reason is what happens against a player who is not weak. An opponent that aims a set way under its best move gives a little away at every move, and a player who gives nothing away most of the time beats it. With the sharpness, the opponent plays its best move as often as the participant does. And a position in which every move is worth the same says nothing of a player, so a game that is decided does not make its winner look good.

For the opponent's own moves the share of the points has a blind spot: once a game is won, every move that keeps it won is worth the same, and an opponent that draws among them does not finish the game. So above an even score the opponent goes by Stockfish's score itself, at the rate the share has at an even score (a pawn is worth 0.09 of the points there), up to 15 pawns, and a mate is worth more, the sooner the more. In a position it is losing it plays by the share as everywhere else: it does not hold out to the last.

### What was measured

Both were played against stand-in participants: this package's own Stockfish levels, from 200 to 2200 Elo. A stand-in is no person. A Stockfish level errs in its own way, so the numbers say how the opponent does against such a player. How people fare against it is not measured yet.

The first table is the share of the points that a stand-in took (a win is 1, a draw a half).

| Stand-in | Against their formulas | Against `adaptive` | Against `adaptive?sharper=1.25` | Against `adaptive` on a staircase of its own settings |
|---|---|---|---|---|
| 200 Elo | 0.50 | 0.52 | 0.22 | 0.47 |
| 600 Elo | 0.53 | 0.48 | 0.21 | 0.48 |
| 1000 Elo | 0.75 | 0.43 | 0.21 | 0.48 |
| 1400 Elo | 0.91 | 0.49 | 0.29 | 0.50 |
| 1800 Elo | 0.97 | 0.49 | 0.27 | 0.48 |
| 2200 Elo | 0.94 | 0.68 | 0.55 | 0.52 |

Their formulas had 16 games against each level, each game from nothing. The paper leaves three things open, which were filled in: scores are capped at 15 pawns, the rating is trusted in full from the player's 20th move, and one move in five is drawn among the three nearest to the aim. `adaptive` had 48 games in a row against each level in each column, with its memory kept. On the staircase it was 1.12 times sharper after each game the stand-in won, and as much less sharp after each game the stand-in lost.

Against their formulas a weak stand-in gets an even game, and a strong one wins nearly every game. Against `adaptive` the stand-ins from 200 to 1800 Elo get an even game, between 0.43 and 0.52 of the points, and the one of 2200 Elo keeps an edge. A quarter sharper, the opponent takes three quarters of the points from all but the strongest. On a staircase of its own settings every stand-in gets an even game, the strongest too, with the opponent between 0.85 and 1.12 times as sharp as the stand-in in the later half of the games (the medians).

A game against `adaptive` took 36 to 46 moves of each side, and 60 against the weakest stand-in (the medians). Between 2 % and 8 % of the games were drawn.

The second table is how fast it finds a level: the level it noted after the stand-in's 10th, 20th and 30th move of a first game, when it knows nothing of the player. Each cell is the median of 16 first games, and where the middle half of them lies.

| Stand-in | After 10 moves | After 20 moves | After 30 moves |
|---|---|---|---|
| 200 Elo | 407 (306 to 500) | 372 (298 to 514) | 314 (282 to 385) |
| 600 Elo | 592 (488 to 788) | 622 (508 to 814) | 671 (527 to 866) |
| 1000 Elo | 806 (664 to 989) | 965 (794 to 1049) | 1032 (777 to 1104) |
| 1400 Elo | 1600 (1109 to 2506) | 1630 (1181 to 2274) | 1388 (1174 to 2313) |
| 1800 Elo | 2022 (1523 to 2671) | 1976 (1250 to 2749) | 2096 (1298 to 2858) |
| 2200 Elo | 2638 (2147 to 2946) | 2076 (1799 to 2469) | 1998 (1755 to 2306) |

Within ten moves it tells a beginner from a club player, and up to 1400 Elo it has the stand-ins in their order. It does not place a player to the hundred Elo in one game: after 20 moves the middle half of the first games is 200 to 300 Elo wide up to 1000 Elo, and 700 to 1500 Elo wide above, where it does not tell 1800 Elo from 2200.

With the games before in its memory it is steadier. Over the 48 games in a row, the sharpness it noted at the end of a game was 2.4 (1.9 to 3.6), 6.6 (5.0 to 8.1), 11.2 (10.3 to 14.1), 21.2 (16.5 to 31.3), 24.4 (21.8 to 58.6) and 31.8 (24.7 to 35.1) for the six stand-ins: the median, the least and the most. As levels, it read the stand-in of 200 Elo as 114 to 297, the one of 600 as 449 to 748, and the one of 1000 as 939 to 1139. From 1400 Elo up the ranges overlap: a judge that looks 6 moves deep tells good play from very good play only on the average of many games.

The paper's own validation was a survey of 19 players, most of them occasional players, of whom 68 % won their game.

`python -m boardgames_gym.games.chess.adaptive_levels` plays these games again: `--games 48 --fresh 16` for the column of `adaptive` and the second table, `--games 48 --fresh 0` with `--sharper 1.25` or `--step 1.12` for the two columns after it, and `--rule paper --games 16 --fresh 0` for their formulas.

### What it takes and what it notes

| Option | Meaning |
|---|---|
| `adaptive?start=1600` | The level the rating starts around, for a participant whose level is roughly known; 1000 without it |
| `adaptive?sharper=1.1` | How many times sharper than the participant it plays: 1 for as sharp, more for an opponent that is harder to beat, less for one that is easier. A little goes a long way: at 1.25 it took three quarters of the points from the stand-ins |

If people's results against it turn out uneven, put it on a [staircase](#a-staircase-of-bots) of its own settings. The rating still finds the participant's level inside a game, and the results then trim the opponent: a step sharper after a game the participant wins, a step less sharp after a game lost. The opponent takes what it has learnt of the participant from step to step.

```python
steps = [f"adaptive?sharper={1.12 ** step:.2f}" for step in range(-6, 7)]     # from 0.51 to 1.97
env = gymnasium.make("Chess-v0", staircase=steps, staircase_start=6, games=None, side="white")
```

With each move, the opponent notes what it played with (`notes` in the tick's record, as JSON): the participant's `sharpness`, the Stockfish level of this package that plays as sharply (`like_elo`), how many of the participant's `moves` the rating rests on, and the share of the points that the participant's latest move `gave_away`.

It scores a position with one search of Stockfish to a depth of 6, and a move takes it some 40 ms (nine in ten under 0.1 s). It keeps its memory across the games of one episode (`games`), in the episode's savestate: an episode that is stopped and taken up again goes on with it. In the first move after that, it scores the positions of the game so far again, which takes about a second.

## Go's own bots

The general bots do not know what a game of Go is for: they fill their own eyes and never pass. Go brings a `greedy` and an `mcts` of its own, which come before the general ones.

| Spec | What it does |
|---|---|
| `greedy` | Looks at the board as a beginner does, one move ahead: it takes what it can take, saves a chain of its own that is about to be taken, threatens a chain of the other side's, and otherwise plays beside the stones that are there |
| `mcts?playouts=N` | Plays `N` games out to their end (200 by default), more of them down the moves that go well. Every move of a game played out also says something about the same move played sooner, so a few hundred games are enough to choose among eighty moves |

Neither puts a stone in an eye of its own, or where it stands with one liberty for the other side to take. Both pass:

- when they have no such move left;
- when the other side has passed and the count is theirs (`greedy` passes back whenever no stone is there to take or to save: the other side says when the game is over);
- `mcts` also passes first, once it is sure to win, the count is its own and next to no point of the board is in doubt; and it gives a game up with a pass when the other side has passed and it wins next to none of its games.

So a game against them ends with two passes and a count. Over games of 9 lines, each bot black in half of them:

| Match | Wins | Time a move |
|---|---|---|
| `greedy` against `random` | 18 to 2 of 20 | under 1 ms |
| `mcts?playouts=300` against `greedy` | 19 to 1 of 20 | 0.2 s |
| `mcts?playouts=1000` against `mcts?playouts=300` | 11 to 1 of 12 | 0.6 s |

With 300 playouts `mcts` takes 0.05 s a move on 7 lines (at 100 playouts), 0.5 s on 13 and 1.5 s on 19. They play like beginners who know the rules well. A stronger opponent is KataGo, below.

## KataGo, at a person's rank

`katago?rank=R` plays Go as people of a rank play: from `20k` (20 kyu, a beginner) to `1k`, then from `1d` to `9d`. It uses [KataGo](https://github.com/lightvector/KataGo), a free Go engine (MIT licence), with the network that KataGo's author trained on games between people. Neither is part of this package.

1. Install KataGo: `brew install katago` on macOS, or a download from [its releases](https://github.com/lightvector/KataGo/releases).
2. Fetch the network (99 MB): `python -m boardgames_gym.games.go.katago`. The command puts the file where the bot looks for it, and checks its hash.
3. If KataGo is not where programs are found, put its path in the variable `BOARDGAMES_KATAGO`. If the network is in another place, put its path in `BOARDGAMES_KATAGO_NETWORK`.
4. Make the env: `gymnasium.make("Go-v0", opponent="katago?rank=10k")`.

For each move the network says how likely a player of the rank is to play on each point, and a move is drawn that way from the bot's seed: 30 ms a move on a Mac with an M4, and a second for the first move. The same position and seed give the same move on the same computer. On another computer the network's numbers can differ in their last digits, and a move then differs once in a great many. `env.provenance()["opponent"]["program"]` gives KataGo's version and the hashes of its file and of the network.

The network was trained on full boards, and it does not end a game well on a small one: it would fill its own eyes before it passed. So the bot ends a game by the rules of Go's own bots: no stone in an eye of its own, none that stands with one liberty and takes nothing, and a pass when no other move is left, when the other side has passed and the game is settled or the count is its own, and first when the game is settled and the count is its own.

The ranks are those of the people whose games the network learned from, on 19 lines. On smaller boards nobody has measured them against people. Against Go's own bots, on 9 lines:

| Match | Wins |
|---|---|
| `katago?rank=20k` against `greedy` | 19 to 1 of 20 |
| `katago?rank=20k` against `mcts?playouts=300` | 8 to 12 of 20 |
| `katago?rank=10k` against `katago?rank=20k` | 19 to 1 of 20 |
| `katago?rank=10k` against `mcts?playouts=1000` | 9 to 7 of 16 |
| `katago?rank=1d` against `katago?rank=10k` | 18 to 2 of 20 |
| `katago?rank=1d` against `mcts?playouts=1000` | 15 to 1 of 16 |

KataGo does not play capture-go. The release that gives the network states no licence for it other than the one of KataGo's repository.

## Several games in one episode

An episode is one game unless `games` says more: `games=5` for five, `games=None` for game after game with no end. Each game gives its own reward, and its result stays on the screen for `feedback_seconds`. With `fixation_seconds`, a cross comes before each game, of a length drawn again for each.

A tick's record names the opponent of the game (`opponent`) and how many games of the episode are over (`games`). `env.results()` lists the games that are over, each with its opponent, its outcome, its number of moves and the last notes of the bot. A savestate holds all of it, so an episode that is stopped in its fifth game goes on from there.

Two kinds of opponent need an episode of several games: a staircase of bots, where the results choose the next opponent, and a bot that learns, which keeps what it learnt of the participant from one game to the next.

## A staircase of bots

With `staircase` in place of `opponent`, an episode is game after game, and the participant's results choose each opponent. After a game the participant wins, the next game is against the bot one step up. After a game lost, it is against the bot one step down. After a draw, it is the same bot. The level the participant settles on is the one where they win about as often as they lose.

```python
steps = [f"stockfish?elo={elo}" for elo in range(100, 2001, 100)]
env = gymnasium.make("Chess-v0", staircase=steps, staircase_start=5, games=None, side="white")
```

| Argument | Meaning |
|---|---|
| `staircase` | The specs of the opponents, two or more, the weakest first. The env makes each of them when it is made, so a staircase with a bot that this computer cannot run is refused at once |
| `staircase_start` | The step of the first game, from 0 |
| `games` | How many games the episode holds, more than one; `None` for game after game with no end, until whoever steps the env stops |

A tick's record names the step of the game (`level`), and `env.results()` gives it for each game that is over.

A bot that learns hands what it has learnt to the next step when that step is the same bot with other options. Another bot starts from nothing.

Chess and Go each have a staircase of their own, of twenty steps: Stockfish from 100 to 2000 Elo by hundreds, and KataGo from 20 kyu to 1 kyu. `boardgames-play --game Chess-v0 --opponent staircase` plays it, begun a quarter of the way up, and the start menu offers it as the last opponent on a computer that has the program.

## When a bot's move is played

The participant plays; `reply_seconds` later, counted in ticks, the bot's move is played. A bot that searches (`alphabeta`, `mcts`) is asked for its move in a process of its own the moment the participant has played, so the ticks in between are on time. If its answer is not there when the move is due, that one tick waits for it.

A bot that learns in a process of its own is asked for its memory the moment a game ends. The memory is taken when the result has been on the screen for `feedback_seconds`, and the tick that ends the feedback waits for it if it is not there.

A window must not wait: `env.thinking()` says whether the next `step` would, and what steps the env can hold its ticks until it does not. `boardgames-play` does, and shows that the opponent is thinking. An experiment has a frame to show at each tick, so it takes a bot that answers within `reply_seconds`.

A bot's move follows from the state and a seed alone, and the seed from the episode's seed and the move's number (in a staircase, from the game's number too). So the same episode seed and the same actions give the same game, in another process and on another computer, whether the answer came early or late: an episode replays from its seed and its actions (`env.provenance()["replay"]`).

## A game's own bots, and how good a state is

A game says how good a state is for a player with `evaluate(state, player)`. `greedy` and `alphabeta` rank states with it. Chess counts pieces; Go counts each side's area as the board stands.

A game brings bots of its own in `bots`, by name, each a function of the game and the spec's options that returns a bot. A game's bot comes before a general one of the same name. In `opponents` a game lists the specs a menu offers for it, the weakest first.

## Write a bot

A bot is an object with one method:

```python
class FirstMove:
    """Plays the first legal move."""

    def choose(self, game, state, seed):
        return game.legal_moves(state)[0]
```

- It returns one of `game.legal_moves(state)`.
- Whatever it draws, it draws from `seed` (`boardgames_gym.core.rng.Draws(seed)`), and nothing that it keeps from one call to the next changes a move. The same state and seed then give the same move everywhere.
- It reads no clock. A search is bounded by its depth or its count, never by seconds.
- If it can take longer than a tick, it says so with `slow = True`, and the env asks it from another process.
- If its moves come from a program outside this package, it gives that program's name and the hash of its file in `about()`, and the env's provenance records them.
- If it has something to say of the move it chose (how strong it plays now), `notes()` gives it as plain data right after `choose`, and the tick's record holds it (`notes`).
- If it learns from the games of an episode, it says so with `learns = True`. Its memory is plain data that the env keeps for it: `choose(game, state, seed, memory)` takes it (None before the first game), and `learn(game, state, memory, player)` gives the memory once a game is over, `player` being the bot's own. Nothing else that it keeps from one call to the next may change a move.
