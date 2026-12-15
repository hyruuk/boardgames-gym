"""The checks of the conformance suite, one function each, and the list of them.

A check takes an env id, plays the game behind it in whatever way shows the thing it checks,
and raises :class:`AssertionError` saying what is wrong. The checks need nothing of a game
but the interface of :class:`boardgames_gym.game.Game`: a new game is checked with no line
written for it.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import zlib
from collections.abc import Callable

import numpy as np

from ..bots import Unavailable
from ..bots.registry import DEFAULT_BOT, GENERIC_BOTS, resolve
from ..bots.registry import make as make_bot
from ..core.buttons import BUTTON_COUNT
from ..core.picks import pick_tree, reading_order
from ..core.rng import Draws, mix
from ..env import BoardEnv
from ..game import CHANCE, Game, as_piece, envs, make_game
from ..problems.categories import categories_of, check_labels
from ..problems.files import check_all, find, packs_for
from ..render.draw import check_painter
from ..render.layout import FRAME_SIZE, make_layout
from ..wrappers import MoveActions
from .digest import digest, presses
from .digest import attempt_seconds
from .digest import make as make_env

#: Playouts a check plays, and the moves it looks at in all of them together.
PLAYOUTS, PLIES = 12, 600
#: The problems of a pack that the suite plays, spread over it; ``prove`` can play them all.
SAMPLE = 60


def env_ids(*names: str) -> list[str]:
    """The registered env ids that ``names`` cover: each name a game's or an env id's; every
    env id when there is no name.

    :raises ValueError: a name is neither a game's nor an env id's.
    """
    registered = envs()
    if not names:
        return list(registered)
    covered = []
    for name in names:
        found = [env_id for env_id, (game, _) in registered.items() if name in (env_id, game)]
        if not found:
            raise ValueError(f"{name!r} is neither a registered game nor an env id: games "
                             f"{sorted({game for game, _ in registered.values()})}, env ids "
                             f"{list(registered)}")
        covered += [env_id for env_id in found if env_id not in covered]
    return covered


def _game(env_id: str) -> Game:
    name, rules = envs()[env_id]
    return make_game(name, **rules)


def _seed(env_id: str, *more: int) -> int:
    return mix(zlib.crc32(env_id.encode()), *more)


def _playouts(env_id: str):
    """Random playouts of the game, as ``(game, state, move)`` for each move played, the
    move None at a playout's last state. Drawn moves are drawn by their weights."""
    game = _game(env_id)
    plies = 0
    for playout in range(PLAYOUTS):
        draws = Draws(_seed(env_id, playout))
        state = game.initial()
        for ply in range(game.max_plies + 1):
            moves = game.legal_moves(state)
            if not moves:
                yield game, state, None
                break
            assert ply < game.max_plies, (
                f"a playout is still going after {game.max_plies} moves, the game's max_plies")
            if game.to_move(state) == CHANCE:
                outcomes = game.chance_outcomes(state)
                move = outcomes[draws.weighted([weight for _, weight in outcomes])][0]
            else:
                move = game.forced(state) or draws.choice(moves)
            yield game, state, move
            state = game.apply(state, move)
            plies += 1
        if plies >= PLIES and playout >= 1:
            return


# ---- the game alone ----------------------------------------------------------------------


def check_rules(env_id: str) -> None:
    """The game says its rules as plain data, and is made again from them."""
    game = _game(env_id)
    described = game.describe()
    assert json.loads(json.dumps(described)) == described, (
        f"describe() is not JSON's types only: {described!r}")
    again = type(game)(**described)
    assert again.describe() == described, (
        f"made again from describe(), the game describes itself as {again.describe()!r}, "
        f"not {described!r}")
    assert again.encode(again.initial()) == game.encode(game.initial()), (
        "made again from describe(), the game starts from another position")
    assert len(game.player_names) == game.players, "one name a player"
    for rule, values in game.menu.items():
        assert rule in described and values, (
            f"menu offers {rule!r}, which is no rule of the game's, or offers no value for it")
        for value in values:
            try:
                type(game)(**{**described, rule: value})
            except ValueError:
                pass    # a value that does not go with the other rules is refused cleanly
            except Exception as error:
                raise AssertionError(f"menu: {rule}={value!r} raised {error!r}, not a "
                                     f"ValueError") from None


def check_board(env_id: str) -> None:
    """The board is well made, the same each time it is asked for, and its pieces can be
    drawn."""
    game = _game(env_id)
    board = game.board()
    assert game.board() == board, "board() gives another board the second time"
    for player in board.flip_for:
        assert 0 <= player < game.players, f"flip_for names player {player}, who is not one"
    for code, painter in game.piece_codes.items():
        try:
            check_painter(painter, game.name)
        except ValueError as error:
            raise AssertionError(f"piece {code!r}: {error}") from None


def check_cursor(env_id: str) -> None:
    """With the four directions the cursor gets from every cell and tile to every other,
    however the board is turned."""
    game = _game(env_id)
    board = game.board()
    for flipped in sorted({False, *(True for _ in board.flip_for)}):
        layout = make_layout(game, board, FRAME_SIZE, flipped)
        ids = [spot.id for spot in layout.spots]
        towards = {spot: {step for step in layout.neighbours[spot].values() if step is not None}
                   for spot in ids}
        for spot, steps in towards.items():
            assert steps <= set(ids), f"from {spot} the cursor goes to {steps - set(ids)}"
        back = {spot: {other for other in ids if spot in towards[other]} for spot in ids}
        for name, links in (("reached from", towards), ("able to reach", back)):
            seen, edge = {ids[0]}, [ids[0]]
            while edge:
                edge = [step for spot in edge for step in sorted(links[spot] - seen)
                        if not seen.add(step)]
            assert seen == set(ids), (
                f"with the board {'turned' if flipped else 'as given'}, "
                f"{sorted(set(ids) - seen)} is not {name} {ids[0]} with the four directions")


def check_playouts(env_id: str) -> None:
    """Along random playouts: the game ends, its functions change nothing they are given,
    its states go to text and back, its moves are entered by picks no two of which clash,
    and a playout played again from its moves gives the same states."""
    board = _game(env_id).board()
    ranks = reading_order(board, make_layout(_game(env_id), board))
    spots = {target.id for target in (*board.cells, *board.tiles)}
    cells = {cell.id for cell in board.cells}
    record: list[tuple[str, str | None]] = []
    for game, state, move in _playouts(env_id):
        text = game.encode(state)
        record.append((text, move))
        over = game.result(state) is not None
        mover = game.to_move(state)
        moves = game.legal_moves(state)
        assert (mover is None) == over, (
            f"in {text!r}: to_move is {mover!r} and result is {game.result(state)!r}; nobody "
            f"moves exactly when the game is over")
        assert bool(moves) != over, (
            f"in {text!r}: {len(moves)} legal moves and the game is "
            f"{'over' if over else 'not over'}")
        assert len(set(moves)) == len(moves), f"in {text!r}: a legal move is given twice"
        assert game.encode(game.decode(text)) == text, (
            f"{text!r} decodes to a state that encodes as {game.encode(game.decode(text))!r}")
        standing = game.pieces(state)
        for target, piece in standing.items():
            piece = as_piece(piece)
            assert target in spots, f"in {text!r}: a piece stands on {target!r}, no cell or tile"
            assert piece.code in game.piece_codes and piece.count >= 1, (
                f"in {text!r}: on {target!r} stands {piece!r}, no piece of the game's")
        assert game.observe(state) in game.observation_space(), (
            f"in {text!r}: observe() is not in observation_space()")
        # The move of the playout is asked about when it is one that asks "sure?".
        asks = move is not None and mover != CHANCE and game.confirm(state, move)
        for asked in (None, move) if asks else (None,):
            for cell, code in game.counted(state, asked).items():
                assert cell in cells and code in game.piece_codes, (
                    f"in {text!r}: counted() gives {cell!r} to {code!r}: a cell of the board "
                    f"and a piece code of the game's")
        if asks:
            words = game.question(state, move)
            assert isinstance(words, str) and words and words == game.question(state, move), (
                f"in {text!r}: question() asks {move!r} with {words!r}: words, and the same "
                f"each time")
        if mover == CHANCE:
            outcomes = game.chance_outcomes(state)
            assert outcomes and all(weight > 0 for _, weight in outcomes), (
                f"in {text!r}: what is drawn has no outcome, or one of weight 0")
            assert [outcome for outcome, _ in outcomes] == moves, (
                f"in {text!r}: chance_outcomes and legal_moves are not the same moves in the "
                f"same order")
        elif not over:
            forced = game.forced(state)
            assert forced is None or forced in moves, (
                f"in {text!r}: forced() is {forced!r}, which is not legal")
            try:
                # A move the core plays by itself is entered by nobody: it needs no picks.
                if forced is None:
                    pick_tree(game, state, ranks)
            except ValueError as error:
                raise AssertionError(f"in {text!r}: {error}") from None
            try:
                game.apply(state, "no such move")
            except ValueError:
                pass
            else:
                raise AssertionError(f"in {text!r}: apply() played 'no such move'")
        assert game.encode(state) == text, (
            f"{text!r} became {game.encode(state)!r}: a function changed the state it was given")
    game = _game(env_id)
    state = None
    for text, move in record:
        if state is None:
            state = game.decode(text)
        assert game.encode(state) == text, (
            f"played again from its moves, a playout reaches {game.encode(state)!r}, not "
            f"{text!r}")
        state = None if move is None else game.apply(state, move)


def check_decode(env_id: str) -> None:
    """A text that encodes no state is refused with a ValueError, never another error."""
    game = _game(env_id)
    start = game.encode(game.initial())
    for text in ("", " ", "?", start + "?", start[:-1], start[1:], start.swapcase(),
                 start.replace(" ", ""), start * 2):
        try:
            game.decode(text)
        except ValueError:
            continue
        except Exception as error:
            raise AssertionError(f"decode({text!r}) raised {error!r}, not a ValueError") from None


def check_judgements(env_id: str) -> None:
    """Each question the game answers by its rules has its words, and its answer is yes or
    no, the same each time, wherever a player is to move; a question the game does not have
    is refused."""
    game = _game(env_id)
    for name, words in game.judgements.items():
        try:
            asked = words.format(side=game.player_names[0])
        except (AttributeError, IndexError, KeyError, ValueError):
            asked = ""
        assert asked.strip(), (
            f"judgement {name!r}: its words are {words!r}; a question, with {{side}} at most")
    try:
        answer = game.judge(game.initial(), "no such judgement")
    except ValueError:
        pass
    else:
        raise AssertionError(f"judge() answers {answer!r} to 'no such judgement'")
    for game, state, move in _playouts(env_id):
        if move is None or game.to_move(state) == CHANCE:
            continue
        text = game.encode(state)
        for name in game.judgements:
            answer = game.judge(state, name)
            assert isinstance(answer, bool), (
                f"in {text!r}: judge({name!r}) is {answer!r}, neither True nor False")
            assert game.judge(game.decode(text), name) is answer, (
                f"in {text!r}: judge({name!r}) has another answer for the state read back "
                f"from its text")
        assert game.encode(state) == text, (
            f"{text!r} became {game.encode(state)!r}: judge() changed the state it was given")


def check_bots(env_id: str) -> None:
    """Each bot the game can be played against answers a legal move, the same for the same
    state and seed. A bot that learns gives a memory that is plain data, the same from the
    same game, and answers a legal move with it. A bot that cannot be made here is left
    out: one that needs a program this computer does not have, or that does not play by
    these rules."""
    first = last = None
    for game, state, move in _playouts(env_id):
        if move is None:
            last = state
            break
        if first is None and game.to_move(state) != CHANCE:
            first = state
    for name in sorted({*GENERIC_BOTS, *game.bots}):
        try:
            bot = make_bot(resolve(name, game), game)
        except Unavailable:
            continue
        chosen = bot.choose(game, first, 7)
        assert chosen in game.legal_moves(first), (
            f"bot {name!r} answered {chosen!r} in {game.encode(first)!r}")
        assert make_bot(resolve(name, game), game).choose(game, first, 7) == chosen, (
            f"bot {name!r} answers two moves to one state and seed")
        if not getattr(bot, "learns", False):
            continue
        memory = bot.learn(game, last, None, 1)
        assert json.loads(json.dumps(memory)) == memory, (
            f"the memory of bot {name!r} is not plain data: {memory!r}")
        assert make_bot(resolve(name, game), game).learn(game, last, None, 1) == memory, (
            f"bot {name!r} learns two things from one game")
        assert bot.choose(game, first, 7, memory) in game.legal_moves(first), (
            f"bot {name!r} answers no legal move once it has a memory")


# ---- the game in the env -----------------------------------------------------------------


def check_gymnasium(env_id: str) -> None:
    """Gymnasium's own checker passes the env."""
    import gymnasium
    from gymnasium.utils.env_checker import check_env
    env = gymnasium.make(env_id, render_mode="rgb_array", disable_env_checker=True)
    check_env(env.unwrapped, skip_render_check=False)


def check_mashing(env_id: str) -> None:
    """Whatever buttons are held, the env never raises, the cursor stays on the board, and
    what it logs is plain data."""
    env = make_env(env_id, side="random", fixation_seconds=[0.0, 0.1], reply_seconds=0.05,
                   feedback_seconds=0.05)
    seed = _seed(env_id, 99)
    observation, _ = env.reset(seed=seed % 2 ** 31)
    spots = {spot.id for spot in env.contents().spots}
    for tick, action in enumerate(presses(seed, 2500, one_in=5)):
        observation, reward, terminated, truncated, info = env.step(action)
        assert observation in env.observation_space, (
            f"tick {tick}: the observation is not in its space")
        assert not truncated and isinstance(reward, float)
        sample = env.sample()
        assert tuple(sample) == env.sample_fields
        assert all(type(value) in (int, str) for value in sample.values()), (
            f"tick {tick}: a sample holds more than whole numbers and words: {sample!r}")
        assert sample["cursor"] in spots, f"tick {tick}: the cursor is on {sample['cursor']!r}"
        if terminated:
            assert sample["outcome"] in ("won", "lost", "draw")
            observation, _ = env.reset(seed=(seed + tick) % 2 ** 31)


def check_buttons_play_every_move(env_id: str) -> None:
    """Every legal move can be played with the buttons alone, with next and select."""
    env = make_env(env_id, reply_seconds=0.0, feedback_seconds=0.0)
    player = MoveActions(env)
    idle = np.zeros(BUTTON_COUNT, np.int8)
    draws = Draws(_seed(env_id, 5))
    _, info = player.reset(seed=3)
    for _ in range(6):
        moves = info["legal_moves"]
        if not moves:
            break
        saved = env.get_state()
        some = moves if len(moves) <= 12 else [moves[len(moves) * place // 12]
                                               for place in range(12)]
        for move in some:
            env.set_state(saved)
            played, over = "", False
            for button in env.presses(move):
                for held in (1, 0):
                    if over:
                        break
                    action = idle.copy()
                    action[button] = held
                    over = env.step(action)[2]
                    played = played or env.sample()["move"]
            assert played.split(" ")[:1] == [move], (
                f"the presses for {move!r} played {played!r}; the position after them is "
                f"{env.sample()['position']!r}")
        env.set_state(saved)
        _, _, terminated, _, info = player.step(draws.choice(moves))
        if terminated:
            break


def check_savestate(env_id: str) -> None:
    """A savestate taken on any tick, put in another env, goes on exactly as the first env
    did: in a game, and in an attempt at a problem of each of the game's packs."""
    timing = {"fixation_seconds": 0.1, "reply_seconds": 0.1, "feedback_seconds": 0.1,
              "render_mode": "rgb_array"}
    _check_savestate(env_id, {"side": "random", **timing})
    for name, pack in packs_for(_game(env_id)).items():
        _check_savestate(env_id, {"problems": name, "order": "shuffle", "preview_seconds": 0.1,
                                  "response_seconds": 3.0,
                                  "attempt_seconds": attempt_seconds(pack, 3.0, 0.1), **timing})


def _check_savestate(env_id: str, arguments: dict) -> None:
    env = make_env(env_id, **arguments)
    seed = _seed(env_id, 17)
    actions = presses(seed, 400)
    env.reset(seed=seed % 2 ** 31)
    saved, record = {}, []
    for tick, action in enumerate(actions):
        if tick in (0, 3, 9, 30, 77, 150, 290):
            saved[tick] = env.get_state()
        _, reward, terminated, _, _ = env.step(action)
        record.append((env.sample(), env.contents(), reward, terminated))
        if terminated:
            break
    other = make_env(env_id, **arguments)
    for tick, state in saved.items():
        other.reset(seed=1)
        other.set_state(state)
        assert other.get_state() == state, f"the state of tick {tick} is another once put back"
        for later in range(tick, len(record)):
            _, reward, terminated, _, _ = other.step(actions[later])
            now = (other.sample(), other.contents(), reward, terminated)
            assert now == record[later], (
                f"from the state of tick {tick}, tick {later} differs: "
                f"{_difference(now, record[later])}")
        assert np.array_equal(other.render(), env.render()), (
            f"from the state of tick {tick}, the last frame differs")


def _difference(one: tuple, other: tuple) -> str:
    """Where two ticks' records differ, in a few words."""
    for name, mine, theirs in zip(("sample", "scene", "reward", "terminated"), one, other):
        if mine != theirs:
            if name == "sample":
                return "; ".join(f"{key}: {mine[key]!r} for {theirs[key]!r}"
                                 for key in mine if mine[key] != theirs[key])
            return f"the {name}"
    return "nothing"


def check_staircase(env_id: str) -> None:
    """In a staircase of opponents, the game after a game won is one step up, the game after
    a game lost one step down, and the game after a draw on the same step, never off either
    end; the episode ends after its games; and a savestate taken after its first game goes
    on exactly as the env did."""
    arguments = {"staircase": [DEFAULT_BOT] * 3, "staircase_start": 1, "games": 2,
                 "side": "random", "fixation_seconds": [0.0, 0.05], "reply_seconds": 0.0,
                 "feedback_seconds": 0.05}
    env = make_env(env_id, **arguments)
    player, draws = MoveActions(env), Draws(_seed(env_id, 23))
    _, info = player.reset(seed=_seed(env_id, 29) % 2 ** 31)
    saved, played, record, terminated = None, [], [], False
    while not terminated:
        if saved is None and info["games"] == 1:
            saved = (env.get_state(), len(played))
        played.append(draws.choice(info["legal_moves"]))
        _, reward, terminated, _, info = player.step(played[-1])
        record.append((env.sample(), reward))
    results = env.results()
    assert [info["games"], len(results)] == [2, 2], f"an episode of 2 games had {results!r}"
    level = 1
    for number, result in enumerate(results):
        assert result["level"] == level, (
            f"game {number + 1} was played on step {result['level']}, not {level}: {results!r}")
        level = min(max(level + {"won": 1, "lost": -1}.get(result["outcome"], 0), 0), 2)
    assert saved is not None, "no state was taken between the two games"
    other = make_env(env_id, **arguments)
    other.reset(seed=1)
    other.set_state(saved[0])
    again = MoveActions(other)
    for place in range(saved[1], len(played)):
        reward = again.step(played[place])[1]
        now = (other.sample(), None, reward, None)
        assert now == (record[place][0], None, record[place][1], None), (
            f"from the state taken after the first game, move {place + 1} differs: "
            f"{_difference(now, (record[place][0], None, record[place][1], None))}")
    assert other.results() == results


def check_scene(env_id: str) -> None:
    """A frame is what its scene says: a cross during the fixation, then every piece on a
    spot and the cursor on one; and it is drawn once for a scene."""
    env = make_env(env_id, fixation_seconds=0.1, render_mode="rgb_array")
    env.reset(seed=2)
    assert env.contents().overlay == "fixation", "the episode does not start on the cross"
    idle = np.zeros(BUTTON_COUNT, np.int8)
    for _ in range(40):
        env.step(idle)
    scene = env.contents()
    assert scene.overlay == "", "the cross is still there after the fixation"
    spots = {spot.id for spot in scene.spots}
    assert {target for target, _, _ in scene.pieces} <= spots
    assert scene.cursor is None or scene.cursor in spots
    frame = env.render()
    assert frame.shape == (scene.size[1], scene.size[0], 3) and frame.dtype == np.uint8, (
        f"a frame is {frame.shape} of {frame.dtype}")
    assert not frame.flags.writeable, "a frame can be written in"
    assert env.render() is frame, "the same scene is drawn twice"


def check_problems(env_id: str) -> None:
    """Every problem of the game's packs is passed by its solution, failed by doing nothing,
    and failed by a wrong answer (of a large pack, :data:`SAMPLE` problems spread over it).
    A problem that names a category names one that the game lists, with its stage."""
    game = _game(env_id)
    listed = categories_of(game)
    for name, pack in packs_for(game).items():
        try:
            check_labels(listed, pack.problems)
        except ValueError as error:
            raise AssertionError(f"pack {name}: {error}") from None
        prove(env_id, name)


def prove(env_id: str, pack_name: str, every: bool = False) -> int:
    """Play the problems of a pack three ways each: its solution has to pass it, doing
    nothing has to fail it, and a wrong answer has to fail it. Return how many were played.

    :param pack_name: one of the game's own packs by name, or a pack file by its path.
    :param every: whether every problem is played, or :data:`SAMPLE` spread over the pack.
    :raises AssertionError: a problem does not fit its game, or is not proved.
    """
    game = _game(env_id)
    try:
        pack = find(game, pack_name)
        check_all(game, pack)
    except ValueError as error:
        raise AssertionError(str(error)) from None
    timing = {"fixation_seconds": 0.0, "reply_seconds": 0.0, "feedback_seconds": 0.0}
    env = make_env(env_id, problems=pack_name, response_seconds=600.0, **timing)
    hurried = make_env(env_id, problems=pack_name, response_seconds=0.25, **timing)
    count = len(pack.problems)
    places = range(count) if every else sorted({count * place // SAMPLE
                                                for place in range(SAMPLE)})
    for index in places:
        problem = pack.problems[index]
        where = f"pack {pack.name!r}, problem {problem.id!r}"
        sample = _attempt(env, index, lambda env, _: env.solution())
        assert (sample["outcome"], sample["reason"]) == ("passed", "solved"), (
            f"{where}: its solution gives {sample['outcome']} ({sample['reason']})")
        sample = _attempt(hurried, index, None)
        assert (sample["outcome"], sample["reason"]) == ("failed", "timeout"), (
            f"{where}: doing nothing gives {sample['outcome']} ({sample['reason']})")
        outcomes = []
        for wrong in range(4 if problem.format == "play" else 3):
            def other(env: BoardEnv, asked: int, wrong: int = wrong) -> str:
                wrongs = [answer for answer in env.answers() if answer != env.solution()]
                return wrongs[wrong % len(wrongs)] if wrongs else env.solution()
            outcomes.append(_attempt(env, index, other)["outcome"])
        each = problem.format != "play"
        assert (all if each else any)(outcome == "failed" for outcome in outcomes), (
            f"{where}: wrong answers give {outcomes}"
            + ("" if each else ": every move tried passes it"))
    return len(places)


def _attempt(env: BoardEnv, index: int,
             answer: Callable[[BoardEnv, int], str] | None) -> dict:
    """Play one attempt at the problem at ``index``, giving ``answer(env, times asked)`` each
    time the env asks (nothing at all when ``answer`` is None), and return the last sample."""
    idle = np.zeros(BUTTON_COUNT, np.int8)
    env.reset(seed=index, options={"problem": index})
    terminated = env.step(idle)[2]
    asked = 0
    for _ in range(100_000):
        if terminated:
            return env.sample()
        if env.sample()["phase"] != "response" or answer is None:
            terminated = env.step(idle)[2]
            continue
        for button in env.presses(answer(env, asked)):
            for held in (1, 0):
                if not terminated and env.sample()["phase"] == "response":
                    action = idle.copy()
                    action[button] = held
                    terminated = env.step(action)[2]
        asked += 1
    raise AssertionError(f"problem {index}: the attempt does not end")


def check_other_process(env_id: str) -> None:
    """Another process, with another hash seed, plays the same episodes to the last bit."""
    here = digest(env_id)
    module = type(_game(env_id)).__module__
    for hash_seed in ("1", "2"):
        there = subprocess.run(
            [sys.executable, "-m", "boardgames_gym.testing.digest", env_id, "--import", module],
            capture_output=True, text=True, check=False,
            env={**os.environ, "PYTHONHASHSEED": hash_seed,
                 "PYTHONPATH": os.pathsep.join(path for path in sys.path if path)})
        assert there.returncode == 0, f"the other process failed: {there.stderr.strip()[-400:]}"
        assert there.stdout.strip() == here, (
            f"with PYTHONHASHSEED={hash_seed} another process plays other episodes: something "
            f"is ordered by a set, or read from outside the state")


#: Every check, in the order they are run: the game alone first, then the game in the env.
CHECKS: tuple[Callable[[str], None], ...] = (
    check_rules, check_board, check_cursor, check_playouts, check_decode, check_judgements,
    check_bots,
    check_gymnasium, check_mashing, check_buttons_play_every_move, check_savestate,
    check_staircase, check_scene, check_problems, check_other_process)
