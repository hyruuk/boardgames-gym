"""Everything shipped that is not this repository's own code is named in PROVENANCE.toml,
under a licence that lets it be given on, and is still the bytes that were fetched."""

import hashlib
import tomllib
from pathlib import Path

import boardgames_gym

REPOSITORY = Path(boardgames_gym.__file__).parent.parent
#: The licences a file from elsewhere may have: each lets anyone use it, change it and give
#: it on, for any purpose. None is "non-commercial", and none is "no licence stated".
OPEN_LICENCES = {"GPL-3.0-or-later", "GPL-2.0-or-later", "LGPL-3.0-or-later", "AGPL-3.0-or-later",
                 "MIT", "BSD-2-Clause", "BSD-3-Clause", "Apache-2.0", "CC0-1.0", "CC-BY-4.0",
                 "CC-BY-SA-4.0", "OFL-1.1", "Bitstream-Vera"}
#: What a file's entry has to say; and where it comes from: a link for a file fetched from
#: elsewhere (with the day it was fetched), the command that writes it for a file made here.
REQUIRED = {"path", "what", "author", "licence", "sha256"}
#: What a game's authors write beside its code, as they write the code: these files are this
#: repository's own writing, under its own licence, and need no entry.
WRITTEN_HERE = ("categories.toml",)


def entries() -> dict[str, dict]:
    with open(REPOSITORY / "PROVENANCE.toml", "rb") as file:
        return {entry["path"]: entry for entry in tomllib.load(file)["file"]}


def test_every_file_of_the_package_that_is_not_python_is_named():
    package = REPOSITORY / "boardgames_gym"
    shipped = {path.relative_to(REPOSITORY).as_posix() for path in package.rglob("*")
               if path.is_file() and path.suffix != ".py" and "__pycache__" not in path.parts
               and not (path.name in WRITTEN_HERE and path.parent.parent.name == "games")}
    unnamed = sorted(shipped - set(entries()))
    assert not unnamed, f"shipped with no entry in PROVENANCE.toml: {unnamed}"
    # A file of that name anywhere else is a file like any other.
    assert not any(path.endswith(WRITTEN_HERE) for path in entries())


def test_every_entry_is_whole_open_and_still_the_file_that_was_fetched():
    for path, entry in entries().items():
        assert REQUIRED <= set(entry), f"{path}: its entry lacks {sorted(REQUIRED - set(entry))}"
        assert entry["licence"] in OPEN_LICENCES, (
            f"{path}: licence {entry['licence']!r} is not one of the open ones this "
            f"repository takes: {sorted(OPEN_LICENCES)}")
        if "generator" in entry:
            assert entry["generator"].startswith("python -m boardgames_gym."), (
                f"{path}: its generator is no command of this package")
        else:
            assert entry.get("source", "").startswith("https://") and "fetched" in entry, (
                f"{path}: an entry gives a link and the day it was fetched, or a generator")
        file = REPOSITORY / path
        assert file.is_file(), f"{path} is named in PROVENANCE.toml and is not there"
        assert hashlib.sha256(file.read_bytes()).hexdigest() == entry["sha256"], (
            f"{path} is not the bytes its entry hashes")
        if "licence_file" in entry:
            assert (REPOSITORY / entry["licence_file"]).is_file(), (
                f"{path}: its licence_file {entry['licence_file']} is not there")
