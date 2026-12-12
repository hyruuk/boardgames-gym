"""The conformance suite: the checks that say when a game is done.

Each check takes an env id and raises :class:`AssertionError`, with what is wrong, when the
game behind it breaks something the core relies on. Run them for a game with
``boardgames-check <game>``, or from pytest:

.. code-block:: python

    import pytest
    from boardgames_gym.testing import CHECKS, env_ids

    @pytest.mark.parametrize("env_id", env_ids("mygame"))
    @pytest.mark.parametrize("check", CHECKS, ids=lambda check: check.__name__)
    def test_conformance(check, env_id):
        check(env_id)
"""

from .conformance import CHECKS, env_ids

__all__ = ["CHECKS", "env_ids"]
