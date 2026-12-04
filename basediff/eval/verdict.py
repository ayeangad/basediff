"""SHIP / REVIEW / BLOCK gate from the pre-registration (docs/log.md, PRE-REGISTRATION).

Three checks on a diff (basediff.eval.diff.compare) of old vs new:
1. accuracy: the new model is not worse than the old one (paired 95% CI of the change).
2. floor: the flip-rate CI overlaps the seed-noise floor's CI (old model vs itself retrained
   with another seed). Without a floor diff this check cannot pass.
3. slices: no slice with n >= 50 has a flip-rate CI above 5%.

The pre-registration says REVIEW when "any of these is borderline" without defining it.
Here (added after the results, see docs/log.md D16) a check is borderline when its
95% CI straddles the threshold, and fails when the whole CI is on the wrong side:
  accuracy  pass lo >= 0      borderline lo < 0 <= hi    fail hi < 0
  floor     pass CIs overlap  fail otherwise (borderline if no floor was given)
  slices    pass hi <= 5%     borderline lo <= 5% < hi   fail lo > 5%
Any fail -> BLOCK, else any borderline -> REVIEW, else SHIP.
"""

SLICE_MIN_N = 50
SLICE_MAX_FLIP = 0.05


def _status(lo: float, hi: float, threshold: float) -> str:
    """'pass' if the whole CI is at or below threshold, 'fail' if all above."""
    if hi <= threshold:
        return "pass"
    return "fail" if lo > threshold else "borderline"


def verdict(diff: dict, floor: dict | None = None) -> dict:
    checks = {}
    a = diff["acc_diff"]
    checks["accuracy"] = {"status": "pass" if a["lo"] >= 0 else ("fail" if a["hi"] < 0 else "borderline"),
                          "detail": f"change {a['diff']:+.1%} [{a['lo']:+.1%}, {a['hi']:+.1%}]"}
    lo, hi = diff["flip_ci"]
    if floor is None:
        checks["floor"] = {"status": "borderline", "detail": "no seed-noise floor given"}
    else:
        flo, fhi = floor["flip_ci"]
        checks["floor"] = {"status": "pass" if lo <= fhi and flo <= hi else "fail",
                           "detail": f"flips [{lo:.1%}, {hi:.1%}] vs floor [{flo:.1%}, {fhi:.1%}]"}
    slices = {name: _status(*s["flip_ci"], SLICE_MAX_FLIP)
              for name, s in diff["slices"].items() if s["n"] >= SLICE_MIN_N}
    worst = "fail" if "fail" in slices.values() else ("borderline" if "borderline" in slices.values() else "pass")
    fails = [k for k, v in slices.items() if v == "fail"]
    border = [k for k, v in slices.items() if v == "borderline"]
    parts = ([f"above 5%: {', '.join(fails)}"] if fails else []) + \
            ([f"CI straddles 5%: {', '.join(border)}"] if border else [])
    checks["slices"] = {"status": worst, "detail": "; ".join(parts) or "all slices clear",
                        "per_slice": slices}
    statuses = [c["status"] for c in checks.values()]
    v = "BLOCK" if "fail" in statuses else ("REVIEW" if "borderline" in statuses else "SHIP")
    return {"verdict": v, "checks": checks}
