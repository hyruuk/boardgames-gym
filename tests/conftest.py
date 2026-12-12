"""The toy games and the broken ones register themselves here, so every test and the
conformance suite see them."""

import toys  # noqa: F401  (registers ToyDice-v0, ToyPicks-v0 and ToyPicksLines-v0)
import broken  # noqa: F401, E402  (registers the Broken*-v0 envs)
