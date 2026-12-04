"""Per-example comparison of an old and a new model on the same labelled items.

The diff has the same core fields as basediff.eval.diff.compare (so the study's
pre-registered verdict still applies) plus per-item kinds for the paired gate.
"""
from collections import Counter

from basediff.core.io import GOLD_KEYS, POSITION, PRED_KEYS, BasediffError, by_id, has_ids, pick_key, read_rows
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


def unwrap(v):
    """The answer inside a provider response object, if `v` is one: OpenAI chat completions
    (choices[0].message: tool calls if any, else content), OpenAI Responses (output_text)
    and content-block messages (text blocks, or tool_use blocks as calls). Anything else as is."""
    if not isinstance(v, dict):
        return v
    if isinstance(v.get("choices"), list) and v["choices"]:
        c = v["choices"][0]
        msg = c.get("message") or c.get("delta") or {}
        if msg.get("tool_calls"):
            return {"tool_calls": msg["tool_calls"]}
        return msg.get("content", c.get("text"))
    if "output_text" in v and isinstance(v["output_text"], str):
        return v["output_text"]
    if v.get("type") == "message" and isinstance(v.get("content"), list):
        blocks = v["content"]
        uses = [{"name": b.get("name"), "arguments": b.get("input", {})} for b in blocks if b.get("type") == "tool_use"]
        if uses:
            return uses
        return "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
    return v


def score_file(path, gold: dict, scorer, id_key: str, pred_key: str | None, allow_missing: bool,
               key_required: bool = True):
    rows = read_rows(path)
    key = pick_key(rows, pred_key, PRED_KEYS, "pred", path, required=key_required)
    if id_key == POSITION and len(rows) != len(gold):
        raise BasediffError(f"{path}: {len(rows)} rows but the gold has {len(gold)}; without ids, rows are "
                            f"matched by order, so the counts must agree (or add an id column)")
    preds = by_id(rows, id_key, path)
    missing = [i for i in gold if i not in preds]
    extra = [i for i in preds if i not in gold]
    if missing and not allow_missing:
        sample = f"; its own ids look like {next(iter(preds))!r}" if extra else ""
        raise BasediffError(
            f"{path}: {len(missing)} of {len(gold)} gold ids have no prediction (first missing: {missing[0]!r}{sample}). "
            f"If ids do not line up this is a join problem, not a regression. "
            f"Pass --allow-missing to score them as wrong.")
    scored = {}
    for i, g in gold.items():
        row = preds.get(i)
        p = unwrap(row.get(key)) if (row is not None and key) else None
        try:
            scored[i] = (p, scorer(p, g["__gold__"], row))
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


def compare_files(old_path, new_path=None, gold_path=None, scorer: str = "normalized", *, floor_path=None,
                  fields=None, slice_by=None, id_key="id", gold_key=None, pred_key=None,
                  old_key=None, new_key=None, allow_missing=False, strict_types=False) -> dict:
    """Compare two models' predictions.

    - Two files: `old_path` and `new_path`, answers under `pred_key` (detected if None).
    - One file holding both: pass only `old_path`, with `old_key` and `new_key`
      (default: columns named `old` and `new`).
    Gold comes from `gold_path`, or, if None, from a gold key inside the old file.
    Rows are matched by `id_key`; if no file has that column, by order.
    Returns the diff, the floor diff (old vs floor, if given), the scored rows and keys used."""
    if new_path is None:
        first = read_rows(old_path)[0]
        old_key = old_key or ("old" if "old" in first else None)
        new_key = new_key or ("new" if "new" in first else None)
        if not (old_key and new_key):
            raise BasediffError(f"{old_path}: one file was given, so it must hold both answers: pass --old-key "
                                f"and --new-key (keys: {', '.join(k for k in first if not k.startswith('__'))}), "
                                f"or give a second file")
        new_path = old_path
    if str(old_path) == str(new_path):
        ok, nk = old_key or pred_key, new_key or pred_key
        if ok is None or nk is None or ok == nk:
            raise BasediffError(f"old and new are the same file ({old_path}) read with the same key, so nothing "
                                f"could differ. For one file holding both answers use --old-key and --new-key "
                                f"(e.g. `basediff compare {old_path} --old-key old --new-key new`).")
    gold_src = gold_path or old_path
    gold_rows = read_rows(gold_src)
    if scorer == "given" and not gold_key and not any(k in gold_rows[0] for k in GOLD_KEYS):
        gk = None  # rows carry their own correct/incorrect; no gold answer needed
    else:
        gk = pick_key(gold_rows, gold_key, GOLD_KEYS, "gold", gold_src)
    paths = [p for p in (old_path, new_path, floor_path) if p]
    with_ids = {str(p): has_ids(read_rows(p), id_key, p) for p in {*map(str, paths), str(gold_src)}}
    if all(with_ids.values()):
        ik = id_key
    elif not any(with_ids.values()):
        ik = POSITION
    else:
        lacking = ", ".join(p for p, v in with_ids.items() if not v)
        raise BasediffError(f"some files have an '{id_key}' column and some do not ({lacking}); "
                            f"add ids everywhere, or remove them to match rows by order")
    gold = by_id(gold_rows, ik, gold_src)
    for g in gold.values():
        g["__gold__"] = g[gk] if gk else None
    if slice_by is None:
        slice_by = ["slices"] if "slices" in gold_rows[0] else []
    for col in slice_by:
        if not any(col in r for r in gold_rows):
            raise BasediffError(f"{gold_src}: no '{col}' column to slice by (keys: "
                                f"{', '.join(k for k in gold_rows[0] if not k.startswith('__'))})")
    fn = load_scorer(scorer, fields, strict_types=strict_types)
    need_key = scorer != "given"
    old, old_info = score_file(old_path, gold, fn, ik, old_key or pred_key, allow_missing, need_key)
    new, new_info = score_file(new_path, gold, fn, ik, new_key or pred_key, allow_missing, need_key)
    diff = compare_scored(old, new, gold, slice_by)
    files = {"old": {"path": str(old_path), **old_info}, "new": {"path": str(new_path), **new_info},
             "gold": {"path": str(gold_src), "key": gk}, "scorer": scorer, "slice_by": slice_by,
             "matched_by": "order" if ik == POSITION else ik}
    floor = None
    if floor_path:
        fl, fl_info = score_file(floor_path, gold, fn, ik, old_key or pred_key, allow_missing, need_key)
        floor = compare_scored(old, fl, gold, slice_by)
        files["floor"] = {"path": str(floor_path), **fl_info}
    diff["files"] = files
    return {"diff": diff, "floor": floor, "old": old, "new": new, "gold": gold}
