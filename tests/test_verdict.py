"""SHIP / REVIEW / BLOCK gate."""
from basediff.eval.verdict import verdict


def d(acc=(0.01, 0.0, 0.02), flip_ci=(0.01, 0.03), slices=None):
    diff, lo, hi = acc
    return {"acc_diff": {"diff": diff, "lo": lo, "hi": hi}, "flip_ci": flip_ci,
            "slices": slices or {"hard": {"n": 100, "flip_ci": (0.0, 0.04)}}}


FLOOR = {"flip_ci": (0.01, 0.035)}


def test_ship_when_every_check_passes():
    assert verdict(d(), FLOOR)["verdict"] == "SHIP"


def test_flips_far_above_floor_block():
    assert verdict(d(flip_ci=(0.10, 0.16)), FLOOR)["verdict"] == "BLOCK"


def test_accuracy_ci_through_zero_is_review():
    assert verdict(d(acc=(0.0, -0.02, 0.02)), FLOOR)["verdict"] == "REVIEW"


def test_significantly_worse_accuracy_blocks():
    assert verdict(d(acc=(-0.05, -0.08, -0.02)), FLOOR)["verdict"] == "BLOCK"


def test_slice_straddling_five_percent_is_review_and_small_slices_ignored():
    s = {"hard": {"n": 100, "flip_ci": (0.03, 0.08)}, "tiny": {"n": 10, "flip_ci": (0.3, 0.7)}}
    r = verdict(d(slices=s), FLOOR)
    assert r["verdict"] == "REVIEW" and "tiny" not in r["checks"]["slices"]["per_slice"]


def test_no_floor_cannot_ship():
    assert verdict(d())["verdict"] == "REVIEW"
