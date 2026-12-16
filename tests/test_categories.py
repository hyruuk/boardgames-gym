"""Categories: the file a game lists them in, what is refused in it, and what problems may
say of them."""

import pytest

from boardgames_gym.game import make_game
from boardgames_gym.problems.categories import (SENTENCE, Category, categories_of, check_labels,
                                                file_of, read)
from boardgames_gym.problems.cli import main
from boardgames_gym.problems.model import Problem

GOOD = '''
[[category]]
id = "mate.back-rank"
stage = 5
title = "The back-rank mate"
teaches = ["A king behind its own pawns has no square.", "A rook mates it."]
themes = ["backRankMate"]

[[category]]
id = "tactics.fork"
stage = 4
title = "The fork"
teaches = ["One piece attacks two at once."]
format = "choice"
'''


def written(tmp_path, text):
    path = tmp_path / "categories.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_a_file_gives_its_categories_in_its_order_with_the_keys_of_the_game(tmp_path):
    first, second = read(written(tmp_path, GOOD))
    assert first == Category("mate.back-rank", 5, "The back-rank mate", (
        "A king behind its own pawns has no square.", "A rook mates it."), "play",
        {"themes": ["backRankMate"]})
    assert (second.id, second.format, second.found) == ("tactics.fork", "choice", {})


@pytest.mark.parametrize("change, said", [
    (lambda text: "[pack]\ntitle = 'x'\n", "has no \\[\\[category\\]\\] table"),
    (lambda text: text.replace('title = "The fork"\n', ""), "'tactics.fork' has no title"),
    (lambda text: text.replace('"tactics.fork"', '"Tactics Fork"'), "an id is words in small"),
    (lambda text: text.replace('"tactics.fork"', '"mate.back-rank"'),
     "two categories 'mate.back-rank'"),
    (lambda text: text.replace("stage = 4", "stage = -1"), "stage -1 is no whole number"),
    (lambda text: text.replace("stage = 4", "stage = true"), "stage True is no whole number"),
    (lambda text: text.replace('title = "The fork"', 'title = " "'), "is no words"),
    (lambda text: text.replace('["One piece attacks two at once."]', "[]"),
     "teaches is a list of sentences"),
    (lambda text: text.replace("One piece attacks two at once.", "x" * (SENTENCE + 1)),
     f"a sentence has {SENTENCE + 1} letters"),
    (lambda text: text.replace('"choice"', '"essay"'), "format 'essay' is none of"),
    (lambda text: text + "[[category", "is not TOML"),
])
def test_a_file_that_is_no_list_of_categories_is_refused_with_why(tmp_path, change, said):
    with pytest.raises(ValueError, match=said):
        read(written(tmp_path, change(GOOD)))


def test_a_game_lists_its_categories_beside_its_code_or_lists_none():
    chess = make_game("chess")
    assert file_of(chess).name == "categories.toml" and file_of(chess).parent.name == "chess"
    assert len(categories_of(chess)) == 77
    assert categories_of(make_game("toydrop")) == ()


def test_the_categories_of_chess_are_whole_and_each_theme_is_in_one():
    listed = categories_of(make_game("chess"))
    assert len({category.id for category in listed}) == len(listed)
    assert len({category.title for category in listed}) == len(listed)
    assert {category.stage for category in listed} == set(range(1, 10))
    themes = [theme for category in listed for theme in category.found.get("themes", ())]
    assert len(set(themes)) == len(themes)          # a theme in two would never reach the second
    # The categories with no themes are those of the rules, of stages 1 to 3, which no
    # puzzle is about: chess makes their problems itself.
    rules = [category for category in listed if "themes" not in category.found]
    assert len(rules) == 17 and {category.stage for category in rules} == {1, 2, 3}
    assert {category.format for category in listed} == {"play", "judge", "choice"}
    # The last takes every puzzle that the others leave: Lichess gives each puzzle a goal.
    assert listed[-1].id == "calculation" and set(listed[-1].found["themes"]) == {
        "mate", "crushing", "advantage", "equality"}


def test_a_problem_names_a_listed_category_and_its_stage_or_none():
    listed = (Category("tactics.fork", 4, "The fork", ("One.",)),)
    def problem(name, **labels):
        return Problem(name, "x", line=("move",), labels=labels)

    plain = problem("a")
    forked = problem("b", category="tactics.fork", stage=4)
    no_stage = problem("c", category="tactics.fork")
    check_labels(listed, [plain, forked, no_stage])
    with pytest.raises(ValueError, match="'d' names the category 'tactics.pin', which is none"):
        check_labels(listed, [problem("d", category="tactics.pin")])
    with pytest.raises(ValueError, match="'e' is of stage 5, and its category 'tactics.fork'"):
        check_labels(listed, [problem("e", category="tactics.fork", stage=5)])
    with pytest.raises(ValueError, match="none of the game's 0"):
        check_labels((), [forked])


def test_the_command_prints_the_categories_by_stage_with_their_counts_and_words(capsys):
    with pytest.raises(SystemExit) as stopped:
        main(["categories", "Chess-v0", "--words"])
    out = capsys.readouterr().out
    assert stopped.value.code == 0 and out.startswith("chess: 77 categories; ")
    assert "stage 4\n" in out and "  tactics.fork " in out and "  The fork" in out
    assert "      One piece attacks two at once.\n" in out
    assert "test " in out and "teach " in out and "more " in out
    with pytest.raises(SystemExit) as stopped:
        main(["categories", "toydrop"])
    assert stopped.value.code == 0 and "lists categories" in capsys.readouterr().out
