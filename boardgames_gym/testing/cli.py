"""``boardgames-check``: run the conformance suite for a game, and say when the game is done."""

from __future__ import annotations

import argparse
import importlib
import sys
import time

from .conformance import CHECKS, env_ids
from .digest import save_frames


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="boardgames-check",
        description="Run the conformance suite: the checks every game has to pass. With no "
                    "name, every registered game is checked.")
    parser.add_argument("names", nargs="*", metavar="NAME",
                        help="a game (kinarow) or an env id (ConnectFour-v0)")
    parser.add_argument("-k", dest="word", default="",
                        help="run only the checks whose names hold this word")
    parser.add_argument("--import", dest="modules", action="append", default=[],
                        metavar="MODULE",
                        help="a module to import first: where a game outside the package "
                             "registers itself")
    parser.add_argument("--list", action="store_true", help="list the checks and stop")
    parser.add_argument("--frames", metavar="FOLDER",
                        help="save a few frames of each env there as PNG files, to look at, "
                             "and run no check")
    options = parser.parse_args(arguments)
    if options.list:
        for check in CHECKS:
            print(f"{check.__name__.removeprefix('check_'):26} {check.__doc__.split(chr(10))[0]}")
        return
    for module in options.modules:
        importlib.import_module(module)
    try:
        ids = env_ids(*options.names)
    except ValueError as error:
        parser.error(str(error))
    if options.frames:
        for env_id in ids:
            for path in save_frames(env_id, options.frames):
                print(path)
        return
    failed = 0
    for env_id in ids:
        for check in CHECKS:
            name = check.__name__.removeprefix("check_")
            if options.word not in name:
                continue
            start = time.perf_counter()
            try:
                check(env_id)
            except AssertionError as error:
                failed += 1
                print(f"FAILED  {env_id:18} {name:26} {error}")
            else:
                print(f"ok      {env_id:18} {name:26} {time.perf_counter() - start:5.1f} s")
    print(f"{failed} failed" if failed else "every check passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
