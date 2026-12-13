"""The fonts of the words on a frame and in the play window.

Atkinson Hyperlegible, which the Braille Institute drew to be read with ease, writes what it
has letters for. DejaVu Sans, which has many more, writes the rest.
"""

from __future__ import annotations

from importlib import resources

import pygame

#: For each weight, the fonts to try, in order.
_FILES = {False: ("AtkinsonHyperlegible-Regular.ttf", "DejaVuSans.ttf"),
          True: ("AtkinsonHyperlegible-Bold.ttf", "DejaVuSans-Bold.ttf")}
#: A letter that no font has, and the size at which a font is asked what it has.
_NO_LETTER, _PROBE = "￿", 32


class Fonts:
    """Opens each font once a size, and writes words with the first that has their letters."""

    def __init__(self) -> None:
        pygame.font.init()
        self._opened: dict[tuple[str, int], pygame.font.Font] = {}
        self._known: dict[tuple[str, str], bool] = {}

    def _open(self, name: str, size: int) -> pygame.font.Font:
        if (name, size) not in self._opened:
            with resources.as_file(resources.files("boardgames_gym") / "fonts" / name) as path:
                self._opened[name, size] = pygame.font.Font(str(path), size)
        return self._opened[name, size]

    def _has(self, name: str, letter: str) -> bool:
        """Whether a font has ``letter``: a font draws the same box for every letter it does
        not have, so a letter it has is one that it draws otherwise."""
        if (name, letter) not in self._known:
            probe = self._open(name, _PROBE)

            def drawn(one: str) -> bytes:
                return pygame.image.tobytes(probe.render(one, False, (255, 255, 255)), "RGBA")

            self._known[name, letter] = letter.isspace() or drawn(letter) != drawn(_NO_LETTER)
        return self._known[name, letter]

    def font(self, words: str, size: int, bold: bool = False) -> pygame.font.Font:
        """The font that writes ``words`` at ``size`` pixels: the first that has every letter
        of them, or the last one."""
        *first, last = _FILES[bool(bold)]
        name = next((name for name in first if all(self._has(name, letter) for letter in words)),
                    last)
        return self._open(name, size)

    def width(self, words: str, size: int, bold: bool = False) -> int:
        """How wide ``words`` are, in pixels."""
        return self.font(words, size, bold).size(words)[0]

    def write(self, surface: pygame.Surface, words: str, where: tuple[float, float], size: int,
              colour: tuple[int, int, int], bold: bool = False, anchor: str = "centre") -> int:
        """Write ``words`` centred on ``where``, or starting there (``anchor="left"``), or
        ending there (``"right"``); return their width."""
        written = self.font(words, size, bold).render(words, True, colour)
        where = (round(where[0]), round(where[1]))
        box = written.get_rect(**{{"left": "midleft", "right": "midright"}.get(anchor, "center"):
                                  where})
        surface.blit(written, box)
        return written.get_width()
