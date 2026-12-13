"""KataGo as an opponent: what it is asked, how a move is drawn from its answer, how a game
ends, and what the env says of it. A stand-in program plays the engine, so that the tests
need none; the tests of KataGo itself run where it and its network are installed."""

import shutil
import sys
from pathlib import Path

import pytest

from boardgames_gym.bots.registry import make, resolve
from boardgames_gym.game import make_game
from boardgames_gym.games.go import katago
from boardgames_gym.games.go.katago import RANKS, Engine, KataGo
from boardgames_gym.play.menu import StartMenu
from boardgames_gym.testing.digest import make as make_env
from helpers import wait_for

STAND_IN = [sys.executable, str(Path(__file__).with_name("standin_katago.py"))]
GO = make_game("go")
SEVEN = make_game("go", size=7, komi=0.5)
#: Seven lines, each side alive with two eyes, a white stone that black takes with b1, and
#: d4 left between the two sides.
ALMOST_OVER = (".XXOOO.", "XXXO.OO", ".XXOOOO", "XXX.OOO", "XXXOOOO", "XXXOOOO", "O.XOOOO")


def there() -> bool:
    """Whether KataGo and its network are on this computer."""
    try:
        katago.found()
        katago.network_file()
    except ValueError:
        return False
    return True


needs_katago = pytest.mark.skipif(not there(), reason="KataGo or its network is not here")


def position(game, rows, turn="X", passes=0):
    return game.decode(f"{'/'.join(rows)} {turn} - {passes} 0 0 0")


@pytest.fixture
def stand_in(monkeypatch, tmp_path):
    """The stand-in program takes KataGo's place, in this process and in a bot's own, and
    what the package writes for KataGo goes to a folder of the test's."""
    network = tmp_path / "network.bin.gz"
    network.write_bytes(b"not a network")
    monkeypatch.setenv("BOARDGAMES_KATAGO", " ".join(f'"{word}"' for word in STAND_IN))
    monkeypatch.setenv("BOARDGAMES_KATAGO_NETWORK", str(network))
    monkeypatch.setattr(katago, "folder", lambda: tmp_path)
    return network


def test_the_ranks_go_from_a_beginner_to_the_strongest():
    assert RANKS[0] == "20k" and RANKS[19] == "1k" and RANKS[20] == "1d" and RANKS[-1] == "9d"
    assert len(RANKS) == 29


def test_the_engine_is_asked_for_the_rank_and_answers_for_every_point(stand_in, tmp_path):
    engine = Engine(katago.found(), stand_in)
    assert engine.version == "stand-in 1"
    policy = engine.policy(9, [("B", "E5"), ("W", "C3")], True, 7.5, "12k")
    assert len(policy) == 82 and policy[40] < 0 and policy[56] < 0      # the two stones
    assert sum(weight for weight in policy if weight > 0) == pytest.approx(1.0)
    settings = (tmp_path / "analysis.cfg").read_text()
    assert "nnRandomize = false" in settings and "numSearchThreadsPerAnalysisThread = 1" in settings
    engine.close()
    with pytest.raises(RuntimeError, match="has stopped"):
        engine.policy(9, [], True, 7.5, "12k")


def test_a_move_is_drawn_as_the_engine_says_and_the_same_for_the_same_seed(stand_in):
    bot = KataGo(GO, rank="10k")
    state = GO.apply(GO.initial(), "e5")
    moves = [bot.choose(GO, state, seed) for seed in range(60)]
    assert set(moves) <= set(GO.legal_moves(state)) - {"pass"} and len(set(moves)) > 10
    near = sum(move in ("d5", "f5", "e4", "e6") for move in moves)       # the stand-in likes
    far = sum(move in ("a1", "a9", "j1", "j9") for move in moves)        # the middle
    assert near > far
    assert moves == [KataGo(GO, rank="10k").choose(GO, state, seed) for seed in range(60)]
    assert bot.about() == {"name": "KataGo stand-in 1", "sha256": bot.about()["sha256"],
                           "network": "network.bin.gz",
                           "network_sha256": bot.about()["network_sha256"]}
    assert len(bot.about()["sha256"]) == 64 == len(bot.about()["network_sha256"])


def test_it_ends_a_game_by_the_rules_of_gos_own_bots(stand_in):
    bot = KataGo(SEVEN, rank="5k")
    black = position(SEVEN, ALMOST_OVER)
    # The stand-in likes a5 and e6 as much as d4, but an eye of one's own is not filled.
    assert {bot.choose(SEVEN, black, seed) for seed in range(30)} <= {"b1", "d4"}
    white = position(SEVEN, ALMOST_OVER, turn="O")
    assert {bot.choose(SEVEN, white, seed) for seed in range(30)} == {"pass"}   # it has won
    assert bot.choose(SEVEN, position(SEVEN, ALMOST_OVER, passes=1), 3) == "pass"
    full = (".XXOOO.", "XXXO.OO", ".XXOOOO", "XXXOOOO", "XXXOOOO", "XXXOOOO", ".XXOOOO")
    assert bot.choose(SEVEN, position(SEVEN, full), 3) == "pass"         # only eyes are left


@pytest.mark.parametrize("arguments, message", [
    ({"rank": "21k"}, "20k to 1k"), ({"rank": 5}, "20k to 1k"), ({"rank": "10d"}, "1d to 9d")])
def test_a_rank_that_is_not_one_is_refused(stand_in, arguments, message):
    with pytest.raises(ValueError, match=message):
        KataGo(GO, **arguments)


def test_capture_go_is_refused_and_a_computer_with_no_katago_says_how_to_get_it(
        stand_in, monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="not capture-go"):
        KataGo(make_game("go", size=7, capture_win=1))
    monkeypatch.setenv("BOARDGAMES_KATAGO_NETWORK", str(tmp_path / "nothing"))
    with pytest.raises(ValueError, match="python -m boardgames_gym.games.go.katago"):
        resolve("katago?rank=10k", GO)
    monkeypatch.setenv("BOARDGAMES_KATAGO", "no-such-katago")
    with pytest.raises(ValueError, match="Install KataGo.*BOARDGAMES_KATAGO"):
        resolve("katago?rank=10k", GO)
    # The menu then starts on an opponent that needs no engine.
    opponent = next(row for row in StartMenu({"game": "Go-v0"}).rows() if row.key == "opponent")
    assert opponent.shown == "mcts?playouts=1000" and "katago?rank=10k" in opponent.values


def test_a_network_that_is_not_the_one_is_said(stand_in, tmp_path):
    (tmp_path / katago.NETWORK).write_bytes(b"something else")
    with pytest.raises(RuntimeError, match="not the network this package was written with"):
        katago.fetch()


def test_the_env_plays_against_it_and_says_which_program_and_network_it_was(stand_in):
    menu = StartMenu({"game": "Go-v0"})
    assert next(row for row in menu.rows() if row.key == "opponent").shown == "katago?rank=20k"
    env = make_env("Go-v0", opponent="katago?rank=15k", side="white", reply_seconds=0.1)
    env.reset(seed=4)
    sample = wait_for(env, "response")
    assert sample["ply"] == 1                                    # black, the bot, has played
    opponent = env.provenance()["opponent"]
    assert opponent["options"] == {"rank": "15k"}
    assert opponent["program"]["name"] == "KataGo stand-in 1"
    assert opponent["program"]["network"] == "network.bin.gz"
    again = make_env("Go-v0", opponent="katago?rank=15k", side="white", reply_seconds=0.1)
    again.reset(seed=4)
    assert wait_for(again, "response")["position"] == sample["position"]
    env.close()
    again.close()


@needs_katago
def test_katago_itself_gives_the_same_move_to_the_same_position_and_seed():
    state = GO.apply(GO.apply(GO.initial(), "e5"), "c3")
    first, second = (make(resolve("katago?rank=8k", GO), GO) for _ in range(2))
    moves = [first.choose(GO, state, seed) for seed in range(6)]
    assert moves == [second.choose(GO, state, seed) for seed in range(6)]
    assert set(moves) <= set(GO.legal_moves(state)) - {"pass"}
    assert first.about()["name"].startswith("KataGo ")
    assert first.about()["network_sha256"] == katago.NETWORK_SHA256
    assert shutil.which("katago") or katago.found()


@needs_katago
def test_katago_itself_plays_a_whole_game_that_ends_by_passes():
    bots = [make(resolve(spec, SEVEN), SEVEN) for spec in ("katago?rank=5k", "greedy")]
    state = SEVEN.initial()
    while SEVEN.result(state) is None:
        state = SEVEN.apply(state, bots[state.turn].choose(SEVEN, state, state.moves))
    assert state.passes == 2 and state.moves < 120
    assert SEVEN.result(state).winner == 0                       # the 5 kyu, as black
