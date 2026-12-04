"""Command line: `basediff compare | diff | report | data`.

    basediff compare OLD.jsonl NEW.jsonl --gold GOLD.jsonl [--scorer normalized|exact|json-fields|tool-call|file.py:fn]
                     [--floor OLD_SEED2.jsonl] [--slice-by COL ...] [--html report.html] [--out diff.json] [--fail-on block|review]
    basediff diff --old OLD.preds.jsonl --new NEW.preds.jsonl --gold GOLD.jsonl [--floor OLD_SEED2.preds.jsonl] [--out diff.json]
    basediff report                      # rebuild results/ from saved predictions
    basediff data --out data --seed 0    # regenerate the synthetic task
"""
import argparse
import json
import sys
from pathlib import Path


def _diff(a) -> int:
    from basediff.eval.diff import diff_files
    from basediff.eval.verdict import verdict
    d = diff_files(a.old, a.new, a.gold)
    floor = diff_files(a.old, a.floor, a.gold) if a.floor else None
    d["verdict"] = verdict(d, floor)
    if a.out:
        Path(a.out).write_text(json.dumps(d, indent=2))
    c = d["counts"]
    print(f"tickets        {d['n']}")
    print(f"accuracy       old {d['old_acc']:.1%}  new {d['new_acc']:.1%}  "
          f"(change {d['acc_diff']['diff']:+.1%}, 95% CI {d['acc_diff']['lo']:+.1%} to {d['acc_diff']['hi']:+.1%})")
    print(f"fixed          {c.get('fix', 0)}")
    print(f"broken         {c.get('flip', 0)}  ({d['flip_rate']:.1%} of all tickets, 95% CI {d['flip_ci'][0]:.1%}-{d['flip_ci'][1]:.1%}; "
          f"{d['flip_rate_of_right']:.1%} of the {d['old_right']} the old model got right)")
    print(f"same mistake   {c.get('both_wrong_same', 0)}  ({d['inherited']:.0%} of the old model's mistakes)")
    print(f"McNemar p      {d['mcnemar_p']:.3g}")
    for name, s in d["slices"].items():
        print(f"  slice {name:<18} n={s['n']:<4} broken {s['flips']:<3} ({s['flip_rate']:.1%})")
    v = d["verdict"]
    print(f"verdict        {v['verdict']}")
    for name, c in v["checks"].items():
        print(f"  {name:<9} {c['status']:<10} {c['detail']}")
    return 0


def _compare(a) -> int:
    from basediff.core import compare_files
    from basediff.core.html import render
    from basediff.eval.verdict import verdict
    res = compare_files(a.old, a.new, a.gold, a.scorer, floor_path=a.floor,
                        fields=a.fields.split(",") if a.fields else None, slice_by=a.slice_by,
                        id_key=a.id_key, gold_key=a.gold_key, pred_key=a.pred_key)
    d, v = res["diff"], None
    v = verdict(d, res["floor"])
    c = d["counts"]
    for name, info in (("old", d["files"]["old"]), ("new", d["files"]["new"])):
        if info["missing"] or info["extra"]:
            print(f"warning: {name}: {info['missing']} gold ids without a prediction (scored wrong), "
                  f"{info['extra']} predictions without a gold id (ignored)", file=sys.stderr)
    print(f"items          {d['n']}")
    print(f"accuracy       old {d['old_acc']:.1%}  new {d['new_acc']:.1%}  "
          f"(change {d['acc_diff']['diff']:+.1%}, 95% CI {d['acc_diff']['lo']:+.1%} to {d['acc_diff']['hi']:+.1%})")
    print(f"fixed          {c.get('fix', 0)}")
    print(f"broken         {c.get('flip', 0)}  ({d['flip_rate']:.1%} of all items, 95% CI {d['flip_ci'][0]:.1%}-{d['flip_ci'][1]:.1%}; "
          f"{d['flip_rate_of_right']:.1%} of the {d['old_right']} the old model got right)")
    print(f"same mistake   {c.get('both_wrong_same', 0)}  ({d['inherited']:.0%} of the old model's mistakes)")
    if res["floor"]:
        f = res["floor"]
        print(f"seed floor     {f['counts'].get('flip', 0)} broken ({f['flip_rate']:.1%}, 95% CI {f['flip_ci'][0]:.1%}-{f['flip_ci'][1]:.1%})")
    print(f"McNemar p      {d['mcnemar_p']:.3g}")
    if d["flip_fields"]:
        print("what broke     " + ", ".join(f"{k} {n}" for k, n in sorted(d["flip_fields"].items(), key=lambda kv: -kv[1])))
    for name, s in d["slices"].items():
        print(f"  slice {name:<22} n={s['n']:<5} broken {s['flips']:<4} ({s['flip_rate']:.1%})")
    print(f"verdict        {v['verdict']}")
    for name, ch in v["checks"].items():
        print(f"  {name:<9} {ch['status']:<10} {ch['detail']}")
    if a.out:
        out = {k: x for k, x in d.items() if k != "kinds"}
        out["verdict"] = v
        out["floor"] = {k: x for k, x in res["floor"].items() if k != "kinds"} if res["floor"] else None
        Path(a.out).write_text(json.dumps(out, indent=2, default=str))
    if a.html:
        Path(a.html).write_text(render(res, v, title=a.title, input_key=a.input_key), encoding="utf-8")
        print(f"report         {a.html}")
    fail = {"block": {"BLOCK"}, "review": {"BLOCK", "REVIEW"}}.get(a.fail_on, set())
    return 1 if v["verdict"] in fail else 0


def _report(a) -> int:
    from basediff.report import main
    main()
    return 0


def _data(a) -> int:
    from basediff.data_gen import generate
    print(json.dumps(generate(Path(a.out), a.seed, a.scale), indent=2))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="basediff", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("compare", help="compare two models' predictions on any labelled task")
    m.add_argument("old", help="old model's predictions (JSONL, one row per item with an id)")
    m.add_argument("new", help="new model's predictions (JSONL)")
    m.add_argument("--gold", required=True, help="labelled items (JSONL)")
    m.add_argument("--scorer", default="normalized",
                   help="exact | normalized (default) | json-fields | tool-call | path/file.py:fn | module:fn")
    m.add_argument("--fields", help="json-fields: comma-separated fields to grade (default: all gold keys)")
    m.add_argument("--floor", help="old model retrained with another seed: the seed-noise floor")
    m.add_argument("--slice-by", nargs="+", help="gold columns to slice by (default: `slices` if present)")
    m.add_argument("--id-key", default="id")
    m.add_argument("--gold-key", help="gold answer key (default: first of gold/output/answer/label/expected/target)")
    m.add_argument("--pred-key", help="prediction key (default: first of pred/prediction/output/answer/response/completion/raw)")
    m.add_argument("--input-key", help="gold column with the model input, shown in the HTML report")
    m.add_argument("--out", help="write the full result as JSON")
    m.add_argument("--html", help="write a self-contained HTML report")
    m.add_argument("--title", default="basediff report")
    m.add_argument("--fail-on", choices=["block", "review"], help="exit 1 on this verdict or worse (for CI)")
    m.set_defaults(fn=_compare)
    d = sub.add_parser("diff", help="per-ticket comparison of two prediction files")
    d.add_argument("--old", required=True)
    d.add_argument("--new", required=True)
    d.add_argument("--gold", required=True)
    d.add_argument("--floor", help="the old recipe retrained with another seed: gives the seed-noise floor")
    d.add_argument("--out")
    d.set_defaults(fn=_diff)
    r = sub.add_parser("report", help="rebuild results/ from saved predictions")
    r.set_defaults(fn=_report)
    g = sub.add_parser("data", help="regenerate the synthetic dataset")
    g.add_argument("--out", default="data")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--scale", type=float, default=1.0)
    g.set_defaults(fn=_data)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
