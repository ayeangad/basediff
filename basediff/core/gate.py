"""SHIP / REVIEW / BLOCK for `basediff compare`.

Separate from basediff/eval/verdict.py, which is the payments study's pre-registered
gate and stays unchanged so its results reproduce. This one is built so that less
evidence can never give a more lenient verdict.

Checks (each pass / borderline / fail):
All gate intervals are Bonett-Price adjusted paired intervals (closed form; unlike a
bootstrap they do not collapse to [0, 0] when nothing differs) or Wilson intervals.
The printed accuracy line uses a paired bootstrap, as in the study.

  accuracy  paired 95% CI of the accuracy change (non-inferiority with margin --tolerance):
            pass if lo >= -tolerance; fail if hi < 0 and lo < -tolerance (clearly worse);
            borderline otherwise.
  noise     how much breaking is acceptable, from one of:
              --floor FILE      the old model run again (another seed, or a second sample).
                                Paired excess = broken(old->new) - broken(old->floor) on the
                                same items, 95% CI, against --tolerance (default 2 pts).
              --max-broken R    a stated budget: Wilson 95% CI of the broken rate against R.
              neither           borderline: no noise level, so the best verdict is REVIEW.
            pass if the CI's upper end <= threshold, fail if its lower end > threshold.
  slices    a slice fails if breaking there is clearly above --slice-tolerance (default 5 pts)
            over the noise level (lower end of a Bonferroni-adjusted CI above it). Slices only
            fail or pass: small slices cannot block on noise, and cannot make SHIP easier.
Less evidence never helps: every pass needs the whole CI on the right side, and CIs widen
as n shrinks, so a small test set lands on REVIEW, never SHIP. When the noise check is
borderline the output says roughly how many items would settle it.
Any fail -> BLOCK; else any borderline -> REVIEW; else SHIP.
"""
import math

from basediff.eval.stats import bonett_price, wilson

Z95 = 1.959963984540054


def _z(alpha: float) -> float:
    """Two-sided normal quantile for 1 - alpha (bisection; stdlib only)."""
    lo, hi = 0.0, 10.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if math.erfc(mid / math.sqrt(2)) > alpha:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _status(lo: float, hi: float, threshold: float) -> str:
    if hi <= threshold:
        return "pass"
    return "fail" if lo > threshold else "borderline"


def _items_needed(n: int, width: float, threshold: float) -> int:
    """Rough n at which the CI would be half as wide as the threshold (width ~ 1/sqrt(n))."""
    return math.ceil(n * (width / (threshold / 2)) ** 2) if threshold > 0 else 0


def gate(diff: dict, floor: dict | None = None, *, max_broken: float | None = None,
         tolerance: float = 0.02, slice_tolerance: float = 0.05) -> dict:
    ids = list(diff["kinds"])
    n = len(ids)
    new_flip = [int(diff["kinds"][i] == "flip") for i in ids]
    checks = {}

    old_ok = [diff["kinds"][i] in ("both_right", "flip") for i in ids]
    new_ok = [diff["kinds"][i] in ("both_right", "fix") for i in ids]
    est, alo, ahi = bonett_price(old_ok, new_ok)
    acc = "pass" if alo >= -tolerance else ("fail" if ahi < 0 else "borderline")
    checks["accuracy"] = {"status": acc,
                          "detail": f"accuracy change {est:+.1%} [{alo:+.1%}, {ahi:+.1%}], margin -{tolerance:.1%}"}

    if floor is not None:
        fl_flip = [int(floor["kinds"][i] == "flip") for i in ids]
        ex_d, lo, hi = bonett_price(fl_flip, new_flip)
        thr = tolerance
        checks["noise"] = {"status": _status(lo, hi, thr), "source": "floor",
                           "detail": f"broken {sum(new_flip) / n:.1%} vs floor {sum(fl_flip) / n:.1%}: "
                                     f"excess {ex_d:+.1%} [{lo:+.1%}, {hi:+.1%}], tolerance {thr:.1%}"}
    elif max_broken is not None:
        lo, hi = wilson(sum(new_flip), n)
        thr = max_broken
        checks["noise"] = {"status": _status(lo, hi, thr), "source": "max-broken",
                           "detail": f"broken {sum(new_flip) / n:.1%} [{lo:.1%}, {hi:.1%}], budget {thr:.1%}"}
    else:
        lo = hi = thr = None
        checks["noise"] = {"status": "borderline", "source": None,
                           "detail": "no noise level given: pass --floor FILE or --max-broken RATE to make SHIP possible"}

    # slices: only clear, multiple-comparison-adjusted excess can fail
    sl = {name: s for name, s in diff["slices"].items() if s["n"] < n}
    k = max(1, len(sl))
    alpha = 0.05 / k
    per_slice, fails = {}, []
    for name, s in sl.items():
        idx = [j for j, i in enumerate(ids) if i in s["ids"]]
        y = [new_flip[j] for j in idx]
        if floor is not None:
            x = [fl_flip[j] for j in idx]
            est, slo, shi = bonett_price(x, y, _z(alpha))
        else:
            base = max_broken or 0.0
            slo, shi = wilson(sum(y), len(y), _z(alpha))
            est, slo, shi = sum(y) / len(y) - base, slo - base, shi - base
        st = "fail" if slo > slice_tolerance else "pass"
        per_slice[name] = {"status": st, "n": len(y), "excess": est, "lo": slo, "hi": shi}
        if st == "fail":
            fails.append(name)
    over = "over the floor" if floor is not None else ("over the budget" if max_broken is not None else "")
    checks["slices"] = {"status": "fail" if fails else "pass", "per_slice": per_slice,
                        "detail": (f"breaking clearly above {slice_tolerance:.0%} {over} in: " + ", ".join(fails)).replace("  ", " ")
                        if fails else f"no slice clearly above {slice_tolerance:.0%} {over}".rstrip()}

    if checks["noise"]["status"] == "borderline" and lo is not None:
        need = _items_needed(n, hi - lo, thr)
        if need > n:
            checks["noise"]["detail"] += f"; too close to call with {n:,} items (roughly {need:,} would settle it)"
    statuses = [c["status"] for c in checks.values()]
    v = "BLOCK" if "fail" in statuses else ("REVIEW" if "borderline" in statuses else "SHIP")
    return {"verdict": v, "checks": checks,
            "settings": {"tolerance": tolerance, "max_broken": max_broken, "slice_tolerance": slice_tolerance}}
