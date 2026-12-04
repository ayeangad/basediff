"""Command line: `basediff compare | diff | report | data`.

    basediff compare OLD.jsonl NEW.jsonl [--gold GOLD.jsonl] [--scorer ...] [--floor OLD_RUN2.jsonl | --max-broken RATE]
                     [--slice-by COL ...] [--html report.html] [--md report.md] [--json result.json]
    basediff diff --old A.preds.jsonl --new B.preds.jsonl --gold test.jsonl [--floor A2.preds.jsonl]   # payments study
    basediff report                      # rebuild results/ from saved predictions (payments study)
    basediff data --out data --seed 0    # regenerate the synthetic payments task

`compare` exits 0 for SHIP, 1 for REVIEW, 2 for BLOCK, and 64 for any usage or input error.
"""
import argparse
import json
import sys
from pathlib import Path

from basediff import __version__
from basediff.core.io import BasediffError

EXIT = {"SHIP": 0, "REVIEW": 1, "BLOCK": 2}
EXIT_ERROR = 64
# the payments study's graded fields (basediff.data_gen.FIELDS, without importing faker)
STUDY_FIELDS = ["beneficiary_name", "account_last4", "amount", "currency", "value_date", "purpose_code", "risk_flag"]


class Parser(argparse.ArgumentParser):
    def error(self, message):  # argparse would exit 2, which reads as BLOCK
        self.print_usage(sys.stderr)
        print(f"error: {message}", file=sys.stderr)
        sys.exit(EXIT_ERROR)


def _pct(x):
    return f"{x:.1%}"


def print_summary(res: dict, v: dict, where: list, what: str = "items") -> None:
    d, fl = res["diff"], res["floor"]
    c, f = d["counts"], d["files"]
    keys = f"gold `{f['gold']['key']}`" if f["gold"]["key"] else "no gold (rows marked correct/incorrect)"
    print(f"keys           {keys}; old `{f['old']['key']}`; new `{f['new']['key']}`; scorer {f['scorer']}")
    for name in ("old", "new", "floor"):
        info = f.get(name)
        if info and (info["missing"] or info["extra"]):
            print(f"warning: {name}: {info['missing']} gold ids without a prediction (scored wrong), "
                  f"{info['extra']} predictions without a gold id (ignored)", file=sys.stderr)
    a = d["acc_diff"]
    print(f"{what:<15}{d['n']}")
    print(f"accuracy       old {_pct(d['old_acc'])}  new {_pct(d['new_acc'])}  "
          f"(change {a['diff']:+.1%}, 95% CI {a['lo']:+.1%} to {a['hi']:+.1%})")
    print(f"fixed          {c.get('fix', 0)}")
    print(f"broken         {c.get('flip', 0)}  ({_pct(d['flip_rate'])} of all {what}, 95% CI "
          f"{_pct(d['flip_ci'][0])}-{_pct(d['flip_ci'][1])}; {_pct(d['flip_rate_of_right'])} of the "
          f"{d['old_right']} the old model got right)")
    print(f"same mistake   {c.get('both_wrong_same', 0)}  ({d['inherited']:.0%} of the old model's mistakes)")
    if fl:
        print(f"floor          {fl['counts'].get('flip', 0)} broken between old and the floor run "
              f"({_pct(fl['flip_rate'])}, 95% CI {_pct(fl['flip_ci'][0])}-{_pct(fl['flip_ci'][1])})")
    print(f"McNemar p      {d['mcnemar_p']:.3g}")
    if d.get("flip_reasons"):
        top = sorted(d["flip_reasons"].items(), key=lambda kv: -kv[1])[:4]
        print("why it broke   " + "; ".join(f"{r} ({k})" for r, k in top) + "   [first problem per item]")
    if d["flip_fields"]:
        top = sorted(d["flip_fields"].items(), key=lambda kv: -kv[1])[:6]
        print("parts wrong    " + ", ".join(f"{k} {n}" for k, n in top) + "   [an item can have several]")
    for w in where:
        print(f"where          {w['slice']}: {w['flips']}/{w['n']} broken ({_pct(w['rate'])} vs "
              f"{_pct(w['rest_rate'])} elsewhere, Holm p {w['p_holm']:.2g})")
    print(f"verdict        {v['verdict']}")
    for name, ch in v["checks"].items():
        print(f"  {name:<9} {ch['status']:<10} {ch['detail']}")


def result_json(res: dict, v: dict, where: list) -> dict:
    def clean(d):
        out = {k: x for k, x in d.items() if k != "kinds"}
        out["slices"] = {n: {k: x for k, x in s.items() if k != "ids"} for n, s in d["slices"].items()}
        return out
    return {"schema_version": 1, "basediff_version": __version__, "verdict": v, "where_it_breaks": where,
            "diff": clean(res["diff"]), "floor": clean(res["floor"]) if res["floor"] else None,
            "items": {i: res["diff"]["kinds"][i] for i in res["diff"]["kinds"]}}


def _compare(a) -> int:
    from basediff.core import compare_files
    from basediff.core.gate import gate
    from basediff.core.report import render_html, render_md
    from basediff.core.where import where_it_breaks
    if a.floor and a.max_broken is not None:
        raise BasediffError("pass --floor or --max-broken, not both")
    res = compare_files(a.old, a.new, a.gold, a.scorer, floor_path=a.floor,
                        fields=a.fields.split(",") if a.fields else None, slice_by=a.slice_by,
                        id_key=a.id_key, gold_key=a.gold_key, pred_key=a.pred_key,
                        allow_missing=a.allow_missing, strict_types=a.strict_types)
    v = gate(res["diff"], res["floor"], max_broken=a.max_broken, tolerance=a.tolerance,
             slice_tolerance=a.slice_tolerance)
    where = where_it_breaks(res["diff"])
    print_summary(res, v, where)
    if a.json:
        Path(a.json).write_text(json.dumps(result_json(res, v, where), indent=2, default=str))
    if a.md:
        Path(a.md).write_text(render_md(res, v, where, title=a.title), encoding="utf-8")
    if a.html:
        Path(a.html).write_text(render_html(res, v, where, title=a.title, input_key=a.input_key,
                                            limit=a.max_examples), encoding="utf-8")
    for label, path in (("json", a.json), ("markdown", a.md), ("html", a.html)):
        if path:
            print(f"wrote          {label}: {path}")
    return EXIT[v["verdict"]]


def _diff(a) -> int:
    """The payments study's diff: `compare` with its 7 graded fields and its pre-registered gate."""
    from basediff.core import compare_files
    from basediff.eval.verdict import verdict
    res = compare_files(a.old, a.new, a.gold, "json-fields", floor_path=a.floor, fields=STUDY_FIELDS,
                        gold_key="output", pred_key="pred")
    v = verdict(res["diff"], res["floor"])
    print_summary(res, v, [], what="tickets")
    if a.out:
        Path(a.out).write_text(json.dumps(result_json(res, v, []), indent=2, default=str))
    return 0


def _report(a) -> int:
    from basediff.report import main
    main()
    return 0


def _data(a) -> int:
    from basediff.data_gen import generate
    print(json.dumps(generate(Path(a.out), a.seed, a.scale), indent=2))
    return 0


def build_parser() -> Parser:
    ap = Parser(prog="basediff", description="Compare an old and a new model example by example.")
    ap.add_argument("--version", action="version", version=f"basediff {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True, parser_class=Parser)

    m = sub.add_parser("compare", help="compare two models' predictions on any labelled task",
                       description="Per-example comparison of an old and a new model, with a SHIP / REVIEW / "
                                   "BLOCK verdict. Exit code: 0 SHIP, 1 REVIEW, 2 BLOCK, 64 error.")
    m.add_argument("old", help="old model's predictions (JSONL, one row per item with an id)")
    m.add_argument("new", help="new model's predictions (JSONL)")
    m.add_argument("--gold", help="labelled items (JSONL). Default: a gold key inside OLD")
    m.add_argument("--scorer", default="normalized",
                   help="normalized (default) | exact | json-fields | tool-call | given | file.py:fn | module:fn")
    m.add_argument("--fields", help="json-fields: comma-separated fields to grade (default: all gold keys)")
    m.add_argument("--strict-types", action="store_true", help="\"5\" no longer equals 5, nor \"true\" true")
    noise = m.add_argument_group("noise level (one of these makes SHIP possible)")
    noise.add_argument("--floor", help="the old model run again (another seed or sample) on the same items")
    noise.add_argument("--max-broken", type=float, help="accepted share of items that break, e.g. 0.02")
    m.add_argument("--tolerance", type=float, default=0.02, help="with --floor: accepted excess over the floor (default 0.02)")
    m.add_argument("--slice-tolerance", type=float, default=0.05,
                   help="a slice blocks if its breaking is clearly above this over the noise level (default 0.05)")
    m.add_argument("--slice-by", nargs="+", help="gold columns to slice by (default: `slices` if present)")
    m.add_argument("--id-key", default="id")
    m.add_argument("--gold-key", help="gold answer key (default: first of gold/expected/label/target/answer/output)")
    m.add_argument("--pred-key", help="prediction key (default: first of pred/prediction/response/completion/output/answer/raw)")
    m.add_argument("--allow-missing", action="store_true", help="score gold ids with no prediction as wrong instead of stopping")
    m.add_argument("--input-key", help="gold column with the model input, shown in the HTML report")
    m.add_argument("--html", help="write a self-contained HTML report (no network requests)")
    m.add_argument("--md", help="write a Markdown summary (for a pull-request comment)")
    m.add_argument("--json", help="write the full result as JSON")
    m.add_argument("--max-examples", type=int, default=200, help="examples per kind in the HTML report (default 200)")
    m.add_argument("--title", default="basediff report")
    m.set_defaults(fn=_compare)

    d = sub.add_parser("diff", help="the payments study's diff (compare with its fields and pre-registered gate)")
    d.add_argument("--old", required=True)
    d.add_argument("--new", required=True)
    d.add_argument("--gold", required=True)
    d.add_argument("--floor", help="the old recipe retrained with another seed: gives the seed-noise floor")
    d.add_argument("--out")
    d.set_defaults(fn=_diff)
    r = sub.add_parser("report", help="rebuild results/ from saved predictions (payments study)")
    r.set_defaults(fn=_report)
    g = sub.add_parser("data", help="regenerate the synthetic payments dataset (needs basediff[study])")
    g.add_argument("--out", default="data")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--scale", type=float, default=1.0)
    g.set_defaults(fn=_data)
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return a.fn(a)
    except BasediffError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_ERROR
    except OSError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
