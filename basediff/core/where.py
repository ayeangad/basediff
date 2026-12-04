"""Where it breaks: slices whose broken rate is higher than the rest of the items.

One-sided Fisher exact test per slice (broken in the slice vs broken outside it),
Holm-corrected across slices. Standard library only.
"""
from math import comb

from basediff.eval.stats import holm


def fisher_greater(k: int, n: int, K: int, N: int) -> float:
    """P(X >= k) for X ~ Hypergeometric(N items, K broken, n drawn): the chance a slice of
    n items holds k or more of the K broken items if breaking were spread evenly."""
    denom = comb(N, n)
    return sum(comb(K, i) * comb(N - K, n - i) for i in range(k, min(n, K) + 1)) / denom


def where_it_breaks(diff: dict, top: int = 3, alpha: float = 0.05) -> list[dict]:
    N, K = diff["n"], diff["counts"].get("flip", 0)
    if K == 0:
        return []
    rows, ps = {}, {}
    for name, s in diff["slices"].items():
        if 0 < s["n"] < N:
            p = fisher_greater(s["flips"], s["n"], K, N)
            rest = (K - s["flips"]) / (N - s["n"])
            rows[name] = {"slice": name, "n": s["n"], "flips": s["flips"], "rate": s["flip_rate"], "rest_rate": rest}
            ps[name] = p
    for name, p in holm(ps).items():
        rows[name]["p_holm"] = p
    hits = [r for r in rows.values() if r["p_holm"] < alpha and r["rate"] > r["rest_rate"]]
    return sorted(hits, key=lambda r: (r["p_holm"], -r["rate"]))[:top]
