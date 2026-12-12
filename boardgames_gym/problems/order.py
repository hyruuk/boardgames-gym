"""Which problem of a pack an episode plays: by its place in the order of the episodes.

The place is the episode's seed, or the place after the last episode's when it has none. In
``sequence`` order the pack is played from its first problem to its last, again and again.
In ``shuffle`` order each run of as many places as the pack has problems plays every problem
once, in an order of that run's own.

So a curriculum that plays a designed pack in its order pins its seed to 0, or to a multiple
of the pack's length.
"""

from __future__ import annotations

from ..core.rng import Draws, mix

#: The orders a pack's problems are played in, one an episode.
ORDERS = ("sequence", "shuffle")
#: What the draw of a shuffled run's order is for, mixed with the run's number to seed it.
_FOR_ORDER = 0x6F72646572


def index_at(place: int, count: int, order: str) -> int:
    """The index of the problem played at ``place``, in a pack of ``count`` problems.

    :raises ValueError: ``order`` is none of :data:`ORDERS`.
    """
    if order == "sequence":
        return place % count
    if order != "shuffle":
        raise ValueError(f"order {order!r}: one of {list(ORDERS)}")
    return Draws(mix(_FOR_ORDER, place // count)).shuffled(range(count))[place % count]
