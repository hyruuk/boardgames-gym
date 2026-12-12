"""boardgames-problems: the packs listed, one shown, one proved."""

import json

import pytest

from boardgames_gym.problems.cli import main


def run(capsys, *arguments: str) -> tuple[int, str]:
    with pytest.raises(SystemExit) as stopped:
        main(list(arguments))
    return stopped.value.code, capsys.readouterr().out


def test_list_names_each_envs_packs_with_their_counts(capsys):
    code, out = run(capsys, "list", "kinarow")
    assert code == 0 and "Gomoku-v0: 0 packs" in out
    assert "connectfour               108  (24 choice, 24 judge, 12 locate, 48 play)" in out
    code, out = run(capsys, "list", "TicTacToe-v0")
    assert out.startswith("TicTacToe-v0: 1 pack\n") and "ConnectFour" not in out


def test_show_gives_a_packs_header_and_counts_or_one_problem(capsys):
    code, out = run(capsys, "show", "TicTacToe-v0", "tictactoe")
    assert code == 0 and '"licence": "CC0-1.0"' in out and '"problems": 108' in out
    assert "labels.family: 24 block, 12 choice-block, 12 choice-win, 24 judge" in out
    assert "first ids: win-001 win-002" in out
    code, out = run(capsys, "show", "TicTacToe-v0", "tictactoe", "judge-001")
    assert json.loads(out)["question"] == "Can black win with one move?"


def test_check_proves_a_pack_and_says_which_problem_is_not_proved(capsys, tmp_path):
    code, out = run(capsys, "check", "TicTacToe-v0")
    assert code == 0 and "ok      tictactoe: 108 problems" in out
    wrong = tmp_path / "wrong.toml"
    wrong.write_text('[[problem]]\nid = "any"\nposition = "X../.../... O"\nline = ["b2"]\n'
                     'accept = ["a1", "a2", "b1", "b3", "c1", "c2", "c3"]\n')
    code, out = run(capsys, "check", "TicTacToe-v0", str(wrong))
    assert code == 1 and "FAILED" in out and "every move tried passes it" in out


def test_what_does_not_exist_stops_the_command_with_why():
    for arguments, message in ((["show", "TicTacToe-v0", "nope"], "neither a pack"),
                               (["show", "TicTacToe-v0", "tictactoe", "nope"], "has no problem"),
                               (["list", "checkersss"], "neither a registered game"),
                               (["show", "Nope-v0", "tictactoe"], "Nope-v0")):
        with pytest.raises(SystemExit, match=message):
            main(arguments)
