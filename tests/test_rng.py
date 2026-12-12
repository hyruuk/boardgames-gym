"""The draws are SplitMix64's, to the bit: what makes an episode the same everywhere."""

import pytest

from boardgames_gym.core.rng import Draws, mix


def test_the_stream_is_splitmix64s():
    # The reference implementation's first outputs for these seeds.
    draws = Draws(0)
    assert [draws.bits() for _ in range(3)] == [
        0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]
    draws = Draws(1234567)
    assert [draws.bits() for _ in range(2)] == [6457827717110365317, 3203168211198807973]


def test_draws_are_pinned():
    draws = Draws(42)
    assert [draws.below(6) for _ in range(10)] == [1, 1, 0, 0, 4, 0, 1, 2, 1, 2]
    assert draws.shuffled(range(8)) == [3, 1, 5, 4, 0, 2, 6, 7]
    assert draws.weighted([1, 0, 3]) == 2
    assert mix(1, 2, 3) == 5246500226706903259


def test_a_seed_follows_from_every_value_and_their_order():
    assert len({mix(1, 2), mix(2, 1), mix(1), mix(1, 2, 0)}) == 4


def test_a_weight_of_zero_is_never_drawn():
    draws = Draws(7)
    assert {draws.weighted([0, 5, 0, 1]) for _ in range(200)} == {1, 3}


def test_what_cannot_be_drawn_is_refused():
    with pytest.raises(ValueError, match="nothing to draw"):
        Draws(1).below(0)
    for weights in ([], [0, 0], [1, -1]):
        with pytest.raises(ValueError, match="weights"):
            Draws(1).weighted(weights)
