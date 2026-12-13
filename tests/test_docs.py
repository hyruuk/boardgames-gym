"""What the documentation shows is true: its Python runs, and its pack is a pack."""

import re
import tomllib
from pathlib import Path

import pytest

import boardgames_gym
from boardgames_gym.game import make_game
from boardgames_gym.problems import design
from boardgames_gym.problems.files import find
from boardgames_gym.testing.conformance import _attempt
from boardgames_gym.testing.digest import make

REPOSITORY = Path(boardgames_gym.__file__).parent.parent


def blocks(path: str, language: str) -> list[str]:
    """The code blocks of a Markdown file that are in ``language``."""
    text = (REPOSITORY / path).read_text(encoding="utf-8")
    return re.findall(rf"```{language}\n(.*?)```", text, flags=re.DOTALL)


@pytest.mark.parametrize("path, block", [("README.md", 0), ("docs/problems.md", 0),
                                         ("docs/trials.md", 0)])
def test_a_python_example_runs_as_it_is_written(path, block, capsys):
    exec(compile(blocks(path, "python")[block], f"{path} block {block}", "exec"), {})
    assert capsys.readouterr().out.strip()


def test_the_pack_written_in_the_problems_reference_is_played_and_solved(tmp_path):
    (tmp_path / "by-hand.toml").write_text(blocks("docs/problems.md", "toml")[0])
    pack = find(make_game("go", size=5), tmp_path / "by-hand.toml")
    assert [problem.format for problem in pack.problems] == ["play", "choice", "judge", "locate"]
    env = make("CaptureGo5x5-v0", problems=tmp_path / "by-hand.toml", reply_seconds=0.0,
               feedback_seconds=0.0)
    for index in range(len(pack.problems)):
        assert _attempt(env, index, lambda env, _: env.solution())["outcome"] == "passed"


def test_the_designs_written_in_the_trials_page_are_designs_that_can_be_met():
    written = [tomllib.loads(block) for block in blocks("docs/trials.md", "toml")]
    whole = [table for table in written if "design" in table]
    assert len(whole) == 2 and len(written) == 3         # the third shows [exclude] alone
    first = (REPOSITORY / "docs/designs/chess-fork-pin.toml").read_text(encoding="utf-8")
    assert whole[0] == tomllib.loads(first)              # the page shows the example file
    for table in whole:
        built = design.build(design.design_from(table))
        assert len(built.packs) == table["design"]["runs"]
    for name, words in (("mate_in_1", "Can white give checkmate with one move?"),
                        ("check", "Is white in check?")):
        assert make_game("chess").judgements[name].format(side="white") == words
        assert f"| chess | `{name}` | {words} |" in (REPOSITORY / "docs/trials.md").read_text(encoding="utf-8")


def test_the_readme_names_every_registered_env_of_the_shipped_games():
    readme = (REPOSITORY / "README.md").read_text(encoding="utf-8")
    from boardgames_gym.game import envs
    for env_id, (game, _) in envs().items():
        if not game.startswith(("toy", "broken", "shadowing")):
            assert f"`{env_id}`" in readme, f"README.md does not name {env_id}"
