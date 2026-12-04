"""Paired statistics used everywhere (PORT_PLAN v2 §5.4). All models answer the same items.

Pure Python, so `basediff compare` installs without numpy/scipy.
"""

import math
import random

Z95 = 1.959963984540054


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts
    (b = old right / new wrong, c = old wrong / new right)."""
    if b + c == 0:
        return 1.0
    # exact two-sided binomial test at p = 0.5: the distribution is symmetric, so the
    # p-value is twice the smaller tail (same as scipy.stats.binomtest for p = 0.5)
    n, k = b + c, min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_bootstrap(
    x: list[bool], y: list[bool], n_boot: int = 1000, seed: int = 0
) -> dict:
    """Mean difference y - x over paired items with a percentile 95% CI."""
    assert len(x) == len(y)
    n = len(x)
    rng = random.Random(seed)
    diffs = [int(b) - int(a) for a, b in zip(x, y)]
    boots = sorted(
        sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)
    )
    return {
        "diff": sum(diffs) / n,
        "lo": boots[int(0.025 * n_boot)],
        "hi": boots[int(0.975 * n_boot) - 1],
    }


def bonett_price(x: list, y: list, z: float = Z95) -> tuple[float, float, float]:
    """Adjusted Wald interval for a paired difference of proportions, mean(y) - mean(x)
    (Bonett & Price 2012). Adds one pseudo-count to each discordant cell, so it keeps a
    sensible width when no item differs (a bootstrap collapses to [0, 0] there).
    Returns (estimate, lo, hi); the estimate is the plain observed difference."""
    n = len(x)
    assert n == len(y) and n > 0
    n12 = sum(1 for a, b in zip(x, y) if b and not a)
    n21 = sum(1 for a, b in zip(x, y) if a and not b)
    p12, p21 = (n12 + 1) / (n + 2), (n21 + 1) / (n + 2)
    d = p12 - p21
    se = math.sqrt(max(0.0, p12 + p21 - d * d) / (n + 2))
    return (n12 - n21) / n, max(-1.0, d - z * se), min(1.0, d + z * se)


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values (monotone)."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for rank, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - rank) * p))
        out[k] = running
    return out
