"""boardgames-problems: the packs listed, one shown, one proved."""

import json

import pytest

from boardgames_gym.problems.cli import main


def run(capsys, *arguments: str) -> tuple[int, str]:
    with pytest.raises(SystemExit) as stopped:
        main(list(arguments))
    return stopped.value.code, capsys.readouterr().out


def test_list_names_each_envs_packs_with_their_counts(capsys):
    code, out = run(capsys, "list", "go")
    assert code == 0 and out.count(": 5 packs\n") == 3
    assert "capture-choice-9x9        150  (150 choice)" in out
    code, out = run(capsys, "list", "CaptureGo5x5-v0")
    assert out.startswith("CaptureGo5x5-v0: 5 packs\n") and "9x9" not in out
    code, out = run(capsys, "list", "toydrop")              # a game that has none
    assert "ToyDrop-v0: 0 packs" in out


def test_show_gives_a_packs_header_and_counts_or_one_problem(capsys):
    code, out = run(capsys, "show", "CaptureGo5x5-v0", "core-5x5")
    assert code == 0 and '"licence": "CC0-1.0"' in out and '"problems": 500' in out
    assert "labels.family: 200 capture-1, 150 capture-2, 150 escape-1" in out
    assert "first ids: capture-1-001 capture-1-002" in out
    code, out = run(capsys, "show", "CaptureGo5x5-v0", "capture-judge-5x5", "capture-judge-001")
    assert json.loads(out)["question"] == "Can white capture a stone with one move?"


def test_check_proves_a_pack_and_says_which_problem_is_not_proved(capsys, tmp_path):
    code, out = run(capsys, "check", "CaptureGo5x5-v0", "cursor-5x5")
    assert code == 0 and "ok      cursor-5x5: 50 problems" in out
    wrong = tmp_path / "wrong.toml"
    points = [f"{column}{row}" for column in "abcde" for row in range(1, 6)]
    accepted = ", ".join(f'"{point}"' for point in points if point != "c3")
    wrong.write_text('[pack]\nrules = {size = 5}\n\n[[problem]]\nid = "any"\n'
                     'position = "...../...../...../...../..... X - 0 0 0 0"\n'
                     f'line = ["c3"]\naccept = [{accepted}, "pass"]\n')
    code, out = run(capsys, "check", "CaptureGo5x5-v0", str(wrong))
    assert code == 1 and "FAILED" in out and "every move tried passes it" in out


def test_what_does_not_exist_stops_the_command_with_why():
    for arguments, message in ((["show", "Go-v0", "nope"], "neither a pack"),
                               (["show", "Go-v0", "core-9x9", "nope"], "has no problem"),
                               (["list", "checkersss"], "neither a registered game"),
                               (["show", "Nope-v0", "core-9x9"], "Nope-v0")):
        with pytest.raises(SystemExit, match=message):
            main(arguments)
