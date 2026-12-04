"""Per-example comparison of an old and a new model on the same labelled items.

Output has the same shape as basediff.eval.diff.compare, so basediff.eval.verdict
applies unchanged.
"""
from collections import Counter

from basediff.core.io import GOLD_KEYS, PRED_KEYS, by_id, pick_key, read_jsonl
from basediff.core.scorers import load_scorer
from basediff.eval.stats import mcnemar_exact, paired_bootstrap, wilson


def _slices_of(row: dict, slice_by: list[str]) -> dict[str, bool]:
    """Slice membership. A dict-of-bools column (like `slices`) gives one slice per key;
    a bool column gives one slice; any other column gives one slice per value."""
    out = {}
    for col in slice_by:
        v = row.get(col)
        if isinstance(v, dict):
            out.update({str(k): bool(x) for k, x in v.items()})
        elif isinstance(v, bool):
            out[col] = v
        elif v is not None:
            out[f"{col}={v}"] = True
    return out


def score_file(path, gold: dict, scorer, id_key: str, pred_key: str | None):
    rows = read_jsonl(path)
    key = pick_key(rows, pred_key, PRED_KEYS, "pred", path)
    preds = by_id(rows, id_key, path)
    extra = [i for i in preds if i not in gold]
    scored = {}
    for i, g in gold.items():
        p = preds[i][key] if i in preds else None
        scored[i] = (p, scorer(p, g["__gold__"]))
    return scored, {"missing": sum(i not in preds for i in gold), "extra": len(extra), "key": key}


def compare_scored(old: dict, new: dict, gold: dict, slice_by: list[str]) -> dict:
    ids = list(gold)
    n = len(ids)
    kinds = {}
    for i in ids:
        a, b = old[i][1], new[i][1]
        if a.correct and b.correct:
            kinds[i] = "both_right"
        elif a.correct:
            kinds[i] = "flip"
        elif b.correct:
            kinds[i] = "fix"
        else:
            same = a.canonical is not None and a.canonical == b.canonical
            kinds[i] = "both_wrong_same" if same else "both_wrong_diff"
    c = Counter(kinds.values())
    old_ok = [old[i][1].correct for i in ids]
    new_ok = [new[i][1].correct for i in ids]
    old_right, old_wrong = sum(old_ok), n - sum(old_ok)
    res = {
        "n": n, "old_right": old_right, "counts": dict(c),
        "old_acc": old_right / n, "new_acc": sum(new_ok) / n,
        "acc_diff": paired_bootstrap(old_ok, new_ok),
        "flip_rate": c["flip"] / n, "flip_ci": wilson(c["flip"], n),
        "flip_rate_of_right": c["flip"] / old_right if old_right else 0.0,
        "flip_ci_of_right": wilson(c["flip"], old_right) if old_right else (0.0, 0.0),
        "fix_rate": c["fix"] / n,
        "mcnemar_p": mcnemar_exact(c["flip"], c["fix"]),
        "inherited": c["both_wrong_same"] / old_wrong if old_wrong else 0.0,
        "inherited_ci": wilson(c["both_wrong_same"], old_wrong) if old_wrong else (0.0, 0.0),
    }
    members = {i: _slices_of(gold[i], slice_by) for i in ids}
    names = sorted({s for m in members.values() for s in m})
    slices = {}
    for name in names:
        idx = [i for i in ids if members[i].get(name)]
        if idx:
            k = sum(kinds[i] == "flip" for i in idx)
            slices[name] = {"n": len(idx), "flips": k, "flip_rate": k / len(idx), "flip_ci": wilson(k, len(idx)),
                            "fixes": sum(kinds[i] == "fix" for i in idx),
                            "old_acc": sum(old[i][1].correct for i in idx) / len(idx),
                            "new_acc": sum(new[i][1].correct for i in idx) / len(idx)}
    res["slices"] = slices
    res["flip_fields"] = dict(Counter(f for i in ids if kinds[i] == "flip"
                                      for f, ok in new[i][1].fields.items() if not ok))
    res["flip_ids"] = [i for i in ids if kinds[i] == "flip"]
    res["fix_ids"] = [i for i in ids if kinds[i] == "fix"]
    res["kinds"] = kinds
    return res


def compare_files(old_path, new_path, gold_path, scorer: str = "normalized", *, floor_path=None,
                  fields=None, slice_by=None, id_key="id", gold_key=None, pred_key=None) -> dict:
    """Compare two prediction files against a gold file. Returns the diff, the floor diff
    (old vs floor, if given) and the scored rows for reports."""
    gold_rows = read_jsonl(gold_path)
    gk = pick_key(gold_rows, gold_key, GOLD_KEYS, "gold", gold_path)
    gold = by_id(gold_rows, id_key, gold_path)
    for g in gold.values():
        g["__gold__"] = g[gk]
    if slice_by is None:
        slice_by = ["slices"] if "slices" in gold_rows[0] else []
    fn = load_scorer(scorer, fields)
    old, old_info = score_file(old_path, gold, fn, id_key, pred_key)
    new, new_info = score_file(new_path, gold, fn, id_key, pred_key)
    diff = compare_scored(old, new, gold, slice_by)
    diff["files"] = {"old": {"path": str(old_path), **old_info}, "new": {"path": str(new_path), **new_info},
                     "gold": {"path": str(gold_path), "key": gk}, "scorer": scorer}
    floor = None
    if floor_path:
        fl, fl_info = score_file(floor_path, gold, fn, id_key, pred_key)
        floor = compare_scored(old, fl, gold, slice_by)
        floor["files"] = {"floor": {"path": str(floor_path), **fl_info}}
    return {"diff": diff, "floor": floor, "old": old, "new": new, "gold": gold}
