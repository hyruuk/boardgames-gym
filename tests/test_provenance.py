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
#: What a file's entry has to say.
REQUIRED = {"path", "what", "source", "author", "licence", "fetched", "sha256"}


def entries() -> dict[str, dict]:
    with open(REPOSITORY / "PROVENANCE.toml", "rb") as file:
        return {entry["path"]: entry for entry in tomllib.load(file)["file"]}


def test_every_file_of_the_package_that_is_not_python_is_named():
    package = REPOSITORY / "boardgames_gym"
    shipped = {path.relative_to(REPOSITORY).as_posix() for path in package.rglob("*")
               if path.is_file() and path.suffix != ".py" and "__pycache__" not in path.parts}
    unnamed = sorted(shipped - set(entries()))
    assert not unnamed, f"shipped with no entry in PROVENANCE.toml: {unnamed}"


def test_every_entry_is_whole_open_and_still_the_file_that_was_fetched():
    for path, entry in entries().items():
        assert REQUIRED <= set(entry), f"{path}: its entry lacks {sorted(REQUIRED - set(entry))}"
        assert entry["licence"] in OPEN_LICENCES, (
            f"{path}: licence {entry['licence']!r} is not one of the open ones this "
            f"repository takes: {sorted(OPEN_LICENCES)}")
        assert entry["source"].startswith("https://"), f"{path}: where it came from is no link"
        file = REPOSITORY / path
        assert file.is_file(), f"{path} is named in PROVENANCE.toml and is not there"
        assert hashlib.sha256(file.read_bytes()).hexdigest() == entry["sha256"], (
            f"{path} is not the bytes its entry hashes")
        if "licence_file" in entry:
            assert (REPOSITORY / entry["licence_file"]).is_file(), (
                f"{path}: its licence_file {entry['licence_file']} is not there")
