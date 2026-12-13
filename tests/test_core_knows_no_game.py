"""Nothing outside ``games/`` imports a game: the core plays what the interface gives it."""

import ast
from pathlib import Path

import boardgames_gym

PACKAGE = Path(boardgames_gym.__file__).parent


def test_no_module_outside_games_imports_a_game():
    shipped = {path.name for path in (PACKAGE / "games").iterdir()
               if path.is_dir() and not path.name.startswith("_")}
    assert shipped == {"chess", "go"}
    offenders = []
    for path in sorted(PACKAGE.rglob("*.py")):
        if "games" in path.relative_to(PACKAGE).parts:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.ImportFrom):
                names = [node.module or "", *(f"{node.module}.{alias.name}"
                                              for alias in node.names)]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            for name in names:
                parts = name.split(".")
                if "games" in parts and set(parts[parts.index("games") + 1:]) & shipped:
                    offenders.append(f"{path.relative_to(PACKAGE)}: {name}")
    assert not offenders, f"the core imports a game: {offenders}"


def test_no_module_outside_games_names_a_game_in_its_code():
    shipped = {path.name for path in (PACKAGE / "games").iterdir()
               if path.is_dir() and not path.name.startswith("_")}
    offenders = []
    for path in sorted(PACKAGE.rglob("*.py")):
        if "games" in path.relative_to(PACKAGE).parts:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            # Names in the code itself; docstrings and comments may give a game as an example.
            if isinstance(node, (ast.Name, ast.Attribute)):
                name = node.id if isinstance(node, ast.Name) else node.attr
                if name.lower() in shipped:
                    offenders.append(f"{path.relative_to(PACKAGE)}:{node.lineno}: {name}")
    assert not offenders, f"the core names a game: {offenders}"
