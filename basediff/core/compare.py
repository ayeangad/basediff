"""Per-example comparison of an old and a new model on the same labelled items.

The diff has the same core fields as basediff.eval.diff.compare (so the study's
pre-registered verdict still applies) plus per-item kinds for the paired gate.
"""
from collections import Counter

from basediff.core.io import GOLD_KEYS, PRED_KEYS, BasediffError, by_id, pick_key, read_jsonl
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


def score_file(path, gold: dict, scorer, id_key: str, pred_key: str | None, allow_missing: bool):
    rows = read_jsonl(path)
    key = pick_key(rows, pred_key, PRED_KEYS, "pred", path)
    preds = by_id(rows, id_key, path)
    missing = [i for i in gold if i not in preds]
    extra = [i for i in preds if i not in gold]
    if missing and not allow_missing:
        raise BasediffError(
            f"{path}: {len(missing)} of {len(gold)} gold ids have no prediction (first: {missing[0]!r}). "
            f"If ids do not line up this is a join problem, not a regression. "
            f"Pass --allow-missing to score them as wrong.")
    scored = {}
    for i, g in gold.items():
        p = preds[i][key] if i in preds else None
        try:
            scored[i] = (p, scorer(p, g["__gold__"], preds.get(i)))
        except BasediffError:
            raise
        except Exception as e:  # a scorer crash should point at the item
            raise BasediffError(f"scorer failed on id {i!r}: {type(e).__name__}: {e}") from None
    return scored, {"key": key, "missing": len(missing), "extra": len(extra)}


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
                            "new_acc": sum(new[i][1].correct for i in idx) / len(idx),
                            "ids": set(idx)}
    res["slices"] = slices
    res["flip_fields"] = dict(Counter(f for i in ids if kinds[i] == "flip"
                                      for f, ok in new[i][1].fields.items() if not ok))
    res["flip_reasons"] = dict(Counter(new[i][1].reason for i in ids if kinds[i] == "flip" and new[i][1].reason))
    res["flip_ids"] = [i for i in ids if kinds[i] == "flip"]
    res["fix_ids"] = [i for i in ids if kinds[i] == "fix"]
    res["same_ids"] = [i for i in ids if kinds[i] == "both_wrong_same"]
    res["kinds"] = kinds
    return res


def compare_files(old_path, new_path, gold_path=None, scorer: str = "normalized", *, floor_path=None,
                  fields=None, slice_by=None, id_key="id", gold_key=None, pred_key=None,
                  allow_missing=False, strict_types=False) -> dict:
    """Compare two prediction files. Gold comes from `gold_path`, or, if None, from a gold
    key inside the old predictions file. Returns the diff, the floor diff (old vs floor,
    if given), the scored rows and which keys were used."""
    gold_src = gold_path or old_path
    gold_rows = read_jsonl(gold_src)
    if scorer == "given" and not gold_key and not any(k in gold_rows[0] for k in GOLD_KEYS):
        gk = None  # rows carry their own correct/incorrect; no gold answer needed
    else:
        gk = pick_key(gold_rows, gold_key, GOLD_KEYS, "gold", gold_src)
    gold = by_id(gold_rows, id_key, gold_src)
    for g in gold.values():
        g["__gold__"] = g[gk] if gk else None
    if slice_by is None:
        slice_by = ["slices"] if "slices" in gold_rows[0] else []
    for col in slice_by:
        if not any(col in r for r in gold_rows):
            raise BasediffError(f"{gold_src}: no '{col}' column to slice by")
    fn = load_scorer(scorer, fields, strict_types=strict_types)
    old, old_info = score_file(old_path, gold, fn, id_key, pred_key, allow_missing)
    new, new_info = score_file(new_path, gold, fn, id_key, pred_key, allow_missing)
    diff = compare_scored(old, new, gold, slice_by)
    files = {"old": {"path": str(old_path), **old_info}, "new": {"path": str(new_path), **new_info},
             "gold": {"path": str(gold_src), "key": gk}, "scorer": scorer, "slice_by": slice_by}
    floor = None
    if floor_path:
        fl, fl_info = score_file(floor_path, gold, fn, id_key, pred_key, allow_missing)
        floor = compare_scored(old, fl, gold, slice_by)
        files["floor"] = {"path": str(floor_path), **fl_info}
    diff["files"] = files
    return {"diff": diff, "floor": floor, "old": old, "new": new, "gold": gold}
