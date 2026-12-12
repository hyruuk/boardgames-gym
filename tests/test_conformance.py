"""Every registered game, the toys included, passes every check of the conformance suite;
and a game that breaks what the core relies on is told so."""

import pytest

from boardgames_gym.testing import CHECKS, conformance, env_ids

SOUND = [env_id for env_id in env_ids() if not env_id.startswith("Broken")]


@pytest.mark.parametrize("env_id", SOUND)
@pytest.mark.parametrize("check", CHECKS, ids=lambda check: check.__name__.removeprefix("check_"))
def test_a_game_conforms(check, env_id):
    check(env_id)


@pytest.mark.parametrize("env_id, check, message", [
    ("BrokenSet-v0", conformance.check_other_process, "another process plays other episodes"),
    ("BrokenText-v0", conformance.check_playouts, "decodes to a state that encodes as"),
    ("BrokenPicks-v0", conformance.check_playouts, "are both entered with"),
    ("BrokenCursor-v0", conformance.check_cursor, "with the four directions"),
    ("BrokenLength-v0", conformance.check_playouts, "still going after 3 moves"),
    ("BrokenPieces-v0", conformance.check_board, "piece 'X'"),
    ("BrokenApply-v0", conformance.check_playouts, r"apply\(\) played 'no such move'"),
    ("BrokenJudge-v0", conformance.check_judgements, "neither True nor False"),
])
def test_a_broken_game_is_told_what_it_breaks(env_id, check, message):
    with pytest.raises(AssertionError, match=message):
        check(env_id)


def test_env_ids_are_found_by_game_or_by_id_and_an_unknown_name_is_refused():
    assert env_ids("kinarow") == ["ConnectFour-v0", "FourInARow-v0", "Gomoku-v0", "TicTacToe-v0"]
    assert env_ids("Gomoku-v0", "kinarow")[0] == "Gomoku-v0"
    with pytest.raises(ValueError, match="neither a registered game nor an env id"):
        env_ids("chess960")
