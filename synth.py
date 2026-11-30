"""Synthetic data: four invented channels, 104 weeks, fixed seed.

The "true" response of each channel is NOT one of the three curves. It is built like in
ctv-planner-it: spend -> impressions (spend / CPM * 1000) -> exposures per person
(impressions / universe) -> reach share with a negative binomial (NBD) exposure model.

Observed weeks only cover a limited spend range per channel, and the measured reach has
multiplicative noise. All numbers are invented: they are not market prices or audiences
of any real publisher.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from third_party import planner

UNIVERSE = 20_000_000  # persons, invented
SEED = 42
WEEKS = 104
NOISE = 0.05  # 5% multiplicative measurement noise


@dataclass(frozen=True)
class Channel:
    name: str
    cpm: float        # euros per thousand impressions (invented)
    k: float          # NBD shape: small k = exposures concentrated on few people
    spend_lo: float   # observed weekly spend range (euros)
    spend_hi: float


CHANNELS = (
    Channel("CTV", cpm=30.0, k=1.5, spend_lo=50_000, spend_hi=200_000),
    Channel("Online video", cpm=12.0, k=0.8, spend_lo=20_000, spend_hi=100_000),
    Channel("Social", cpm=6.0, k=0.4, spend_lo=10_000, spend_hi=60_000),
    Channel("Display", cpm=3.0, k=0.3, spend_lo=5_000, spend_hi=40_000),
)


def true_reach(ch: Channel, spend) -> np.ndarray:
    """Reach share of the universe for a weekly spend, with the NBD model of ctv-planner-it."""
    spend = np.atleast_1d(np.asarray(spend, float))
    means = np.maximum(spend, 0) / ch.cpm * 1000 / UNIVERSE
    return np.array([planner.reach_share(float(m), model="nbd", k=ch.k) for m in means])


def observe(seed: int = SEED, weeks: int = WEEKS, noise: float = NOISE) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Weekly (spend, measured reach) for every channel."""
    rng = np.random.default_rng(seed)
    data = {}
    for ch in CHANNELS:
        x = rng.uniform(ch.spend_lo, ch.spend_hi, weeks)
        y = true_reach(ch, x) * rng.lognormal(0.0, noise, weeks)
        data[ch.name] = (x, np.clip(y, 0, 1))
    return data
