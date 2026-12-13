"""Chess and Go as Gymnasium envs, played with buttons by people and by agents.

Importing the package registers every game and its envs (``Chess-v0``, ``Go-v0`` and the
others) with Gymnasium.
"""

from .game import load_games

load_games()
