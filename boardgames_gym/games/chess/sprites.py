"""The chess pieces as pictures: how the PNG files of ``assets/rhosgfx`` are made from its
SVG files.

``python -m boardgames_gym.games.chess.sprites`` draws each SVG file at :data:`SIZE` pixels
and writes it beside it as a PNG file, which is what the painter loads: a frame then does not
depend on how the computer it is drawn on reads SVG. The pieces are RhosGFX's, given to the
public domain (CC0 1.0), taken from Lichess's repository; PROVENANCE.toml names the commit.
"""

from __future__ import annotations

from pathlib import Path

#: The side of a PNG file, in pixels: several times a square of the largest frame.
SIZE = 256
_FOLDER = Path(__file__).parent / "assets" / "rhosgfx"


def write(folder: Path = _FOLDER) -> list[Path]:
    """Draw every SVG file of ``folder`` and write it there as a PNG file; return the PNG
    files."""
    import pygame
    written = []
    for drawing in sorted(folder.glob("*.svg")):
        picture = pygame.image.load_sized_svg(str(drawing), (SIZE, SIZE))
        path = drawing.with_suffix(".png")
        pygame.image.save(picture, str(path))
        written.append(path)
    return written


if __name__ == "__main__":
    for path in write():
        print(path)
