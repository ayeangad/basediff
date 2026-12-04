"""Task-agnostic `basediff compare`: inputs, scorers, the gate, exit codes and reports."""
import json
import random
from pathlib import Path

import pytest

from basediff.cli import main
from basediff.core import BasediffError, compare_files
from basediff.core.gate import gate
from basediff.core.scorers import calls, json_fields, load_scorer, norm, normalized, tool_call, tool_call_scorer

ROOT = Path(__file__).resolve().parents[1]


def write(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


# --- inputs ---------------------------------------------------------------------
def test_int_and_string_ids_match(tmp_path):
    gold = write(tmp_path / "g.jsonl", [{"id": i, "gold": "a"} for i in range(5)])
    pred = write(tmp_path / "p.jsonl", [{"id": str(i), "pred": "a"} for i in range(5)])
    d = compare_files(pred, pred, gold)["diff"]
    assert d["old_acc"] == 1.0 and d["files"]["old"]["missing"] == 0


def test_missing_ids_stop_unless_allowed(tmp_path):
    gold = write(tmp_path / "g.jsonl", [{"id": i, "gold": "a"} for i in range(5)])
    pred = write(tmp_path / "p.jsonl", [{"id": i, "pred": "a"} for i in range(4)])
    with pytest.raises(BasediffError, match="join problem"):
        compare_files(pred, pred, gold)
    d = compare_files(pred, pred, gold, allow_missing=True)["diff"]
    assert d["old_acc"] == 0.8


def test_key_checked_on_every_row_with_line_number(tmp_path):
    gold = write(tmp_path / "g.jsonl", [{"id": 0, "gold": "a"}, {"id": 1, "gold": "a"}])
    pred = write(tmp_path / "p.jsonl", [{"id": 0, "pred": "a"}, {"id": 1, "other": "a"}])
    with pytest.raises(BasediffError, match=r"p.jsonl:2: no 'pred' key"):
        compare_files(pred, pred, gold)


def test_gold_inside_prediction_file_and_given_scorer(tmp_path):
    old = write(tmp_path / "o.jsonl", [{"id": i, "pred": "x", "expected": "x" if i % 2 else "y"} for i in range(6)])
    d = compare_files(old, old)["diff"]
    assert d["files"]["gold"]["key"] == "expected" and d["old_acc"] == 0.5
    judged = write(tmp_path / "j.jsonl", [{"id": i, "response": "...", "correct": i < 4} for i in range(6)])
    d = compare_files(judged, judged, scorer="given")["diff"]
    assert d["old_acc"] == pytest.approx(4 / 6)


# --- scorers --------------------------------------------------------------------
def test_norm_numbers_case_leading_zeros_and_strict():
    assert norm("1,200.50") == norm(1200.5) == 1200.5
    assert norm("  Hello   World ") == "hello world"
    assert norm("0042") == "0042" != norm("42")
    assert norm("TRUE") is True and norm("TRUE", strict=True) == "true"
    assert normalized("5", 5).correct  # coerced by default
    assert not load_scorer("normalized", strict_types=True)("5", 5).correct


def test_json_fields_reason_and_breakdown():
    s = json_fields(["a", "b"])('<think>x</think>```json\n{"a": "1", "b": 2, "c": 9}\n```', {"a": 1, "b": 3})
    assert not s.correct and s.fields == {"a": True, "b": False} and s.reason == "wrong `b`"


def test_tool_call_two_qwen_json_blocks():
    raw = ('<tool_call>\n{"name": "get_weather", "arguments": {"city": "Pune"}}\n</tool_call>\n'
           '<tool_call>\n{"name": "get_time", "arguments": {"city": "Pune"}}\n</tool_call>')
    assert calls(raw) == [("get_weather", {"city": "pune"}), ("get_time", {"city": "pune"})]


def test_tool_call_qwen3_coder_xml():
    raw = ("<tool_call>\n<function=book_flight>\n<parameter=from>\nBLR\n</parameter>\n"
           "<parameter=passengers>\n2\n</parameter>\n</function>\n</tool_call>")
    gold = {"name": "book_flight", "arguments": {"from": "BLR", "passengers": 2}}
    assert tool_call(raw, gold).correct


def test_tool_call_shapes_order_and_duplicates():
    gold = [{"name": "get_weather", "arguments": {"city": "Pune"}}, {"name": "get_time", "arguments": {}}]
    openai = {"tool_calls": [{"type": "function", "function": {"name": "get_time", "arguments": "{}"}},
                             {"type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"pune\"}"}}]}
    assert tool_call(openai, gold).correct  # order-insensitive, args normalised
    twice = [gold[0], gold[0]]
    assert not tool_call([gold[0]], twice).correct and tool_call(twice, twice).correct


@pytest.mark.parametrize("pred,reason", [
    ([{"name": "get_weather", "arguments": {"city": "Mumbai", "unit": "C"}}], "wrong value in `city`"),
    ([{"name": "get_weather", "arguments": {"unit": "C"}}], "missing argument `city`"),
    ([{"name": "get_weather", "arguments": {"city": "Pune", "unit": "C", "x": 1}}], "extra argument `x`"),
    ([{"name": "get_news", "arguments": {}}], "wrong tool"),
    ("Sorry, I can't help with that.", "no readable call"),
    (None, "no answer"),
])
def test_tool_call_says_why(pred, reason):
    gold = {"name": "get_weather", "arguments": {"city": "Pune", "unit": "C"}}
    assert tool_call(pred, gold).reason == reason


def test_tool_call_strict_types():
    gold = {"name": "f", "arguments": {"n": 2}}
    assert tool_call({"name": "f", "arguments": {"n": "2"}}, gold).correct
    assert not tool_call_scorer(strict=True)({"name": "f", "arguments": {"n": "2"}}, gold).correct


def test_custom_scorer_from_file(tmp_path):
    f = tmp_path / "myscore.py"
    f.write_text("def score(pred, gold):\n    return {'starts': str(pred)[:1] == str(gold)[:1]}\n")
    s = load_scorer(f"{f}:score")
    assert s("apple", "avocado").correct and not s("pear", "avocado").correct


# --- the gate -------------------------------------------------------------------
def _sim(n, broken, floor_broken, fixed, seed=0):
    """old right on 80% of items; new breaks `broken`, the floor run breaks `floor_broken`."""
    rng = random.Random(seed)
    gold, old, new, fl = [], [], [], []
    for i in range(n):
        right = i < int(0.8 * n)
        gold.append({"id": i, "gold": "a"})
        old.append({"id": i, "pred": "a" if right else "b"})
        if right:
            new.append({"id": i, "pred": "b" if rng.random() < broken / 0.8 else "a"})
            fl.append({"id": i, "pred": "b" if rng.random() < floor_broken / 0.8 else "a"})
        else:
            new.append({"id": i, "pred": "a" if rng.random() < fixed / 0.2 else "b"})
            fl.append({"id": i, "pred": "b"})
    return gold, old, new, fl


def _verdict(tmp_path, n, broken, floor_broken=0.02, fixed=0.15, **kw):
    gold, old, new, fl = _sim(n, broken, floor_broken, fixed)
    g, o, w, f = (write(tmp_path / f"{x}{n}.jsonl", r) for x, r in zip("gowf", (gold, old, new, fl)))
    res = compare_files(o, w, g, floor_path=f)
    return gate(res["diff"], res["floor"], **kw)["verdict"]


def test_less_data_is_never_more_lenient(tmp_path):
    # same rates: new breaks 10% where the floor breaks 2%, and accuracy goes up
    assert _verdict(tmp_path, 600, 0.10) == "BLOCK"
    assert _verdict(tmp_path, 60, 0.10) in ("REVIEW", "BLOCK")


def test_equal_breaking_can_ship_with_enough_items(tmp_path):
    assert _verdict(tmp_path, 4000, 0.02, floor_broken=0.02) == "SHIP"
    assert _verdict(tmp_path, 60, 0.02, floor_broken=0.02) == "REVIEW"


def test_max_broken_and_no_noise_level(tmp_path):
    gold, old, new, _ = _sim(3000, 0.005, 0.0, 0.1)
    g, o, w = (write(tmp_path / f"{x}.jsonl", r) for x, r in zip("gow", (gold, old, new)))
    res = compare_files(o, w, g)
    assert gate(res["diff"], max_broken=0.02)["verdict"] == "SHIP"
    v = gate(res["diff"])
    assert v["verdict"] == "REVIEW" and "--max-broken" in v["checks"]["noise"]["detail"]


# --- CLI ------------------------------------------------------------------------
def test_exit_codes_and_outputs(tmp_path):
    gold = write(tmp_path / "g.jsonl", [{"id": i, "gold": "a", "lang": "en" if i < 20 else "hi"} for i in range(40)])
    old = write(tmp_path / "o.jsonl", [{"id": i, "pred": "a"} for i in range(40)])
    new = write(tmp_path / "n.jsonl", [{"id": i, "pred": "<b>a</b>" if i % 2 else "a"} for i in range(40)])
    out, md, page = tmp_path / "d.json", tmp_path / "r.md", tmp_path / "r.html"
    rc = main(["compare", str(old), str(new), "--gold", str(gold), "--max-broken", "0.02", "--slice-by", "lang",
               "--json", str(out), "--md", str(md), "--html", str(page)])
    assert rc == 2
    j = json.loads(out.read_text())
    assert j["schema_version"] == 1 and j["verdict"]["verdict"] == "BLOCK"
    assert "**BLOCK**" in md.read_text()
    html = page.read_text()
    assert "&lt;b&gt;a&lt;/b&gt;" in html and "<b>a</b>" not in html  # model text escaped
    for needle in ("http://", "https://", "src=", "@import", "url("):
        assert needle not in html  # nothing fetched from the network
    assert main(["compare", str(old), str(old), "--gold", str(gold)]) == 1  # identical, no noise level: REVIEW


def test_errors_never_look_like_a_verdict(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        main(["compare", "a.jsonl", "b.jsonl", "--not-a-flag"])
    assert e.value.code == 64
    assert main(["compare", str(tmp_path / "missing.jsonl"), str(tmp_path / "missing.jsonl")]) == 64
    assert "file not found" in capsys.readouterr().err


STUDY = [ROOT / "examples/payments" / f for f in ("gold.jsonl", "A.jsonl", "R1-log.jsonl", "A_prime.jsonl")]


@pytest.mark.skipif(not all(p.exists() for p in STUDY), reason="example files not built")
def test_study_diff_numbers_unchanged(capsys):
    gold, a, r1, a2 = map(str, STUDY)
    assert main(["diff", "--old", a, "--new", r1, "--gold", gold, "--floor", a2]) == 0
    out = capsys.readouterr().out
    for s in ("tickets        600", "fixed          144", "broken         79", "same mistake   49", "verdict        BLOCK"):
        assert s in out


# --- zero observed differences must not mean certainty --------------------------------
def _exact(tmp_path, n, broken=0, floor_broken=0, fixed=0, tag=""):
    """Exact counts: old right on the first 80% of items; new breaks `broken` of those and
    fixes `fixed` of the rest; the floor run breaks `floor_broken` (different items)."""
    right = int(0.8 * n)
    gold = [{"id": i, "gold": "a"} for i in range(n)]
    old = [{"id": i, "pred": "a" if i < right else "b"} for i in range(n)]
    new = [{"id": i, "pred": ("b" if i < broken else "a") if i < right else ("a" if i - right < fixed else "b")}
           for i in range(n)]
    fl = [{"id": i, "pred": "b" if (i < right and right - floor_broken <= i) or i >= right else "a"} for i in range(n)]
    paths = [write(tmp_path / f"{k}{n}{tag}.jsonl", r) for k, r in zip("gonf", (gold, old, new, fl))]
    res = compare_files(paths[1], paths[2], paths[0], floor_path=paths[3])
    return gate(res["diff"], res["floor"])


def test_no_flips_on_a_tiny_set_is_review_not_ship(tmp_path):
    g = write(tmp_path / "g.jsonl", [{"id": i, "gold": "a"} for i in range(15)])
    o = write(tmp_path / "o.jsonl", [{"id": i, "pred": "a"} for i in range(15)])
    res = compare_files(o, o, g, floor_path=o)
    v = gate(res["diff"], res["floor"])
    assert v["verdict"] == "REVIEW" and v["checks"]["noise"]["status"] == "borderline"
    assert main(["compare", str(o), str(o), "--gold", str(g), "--floor", str(o)]) == 1
    # 40 items, the new model fixes 10 and breaks none: still too few items to SHIP
    assert _exact(tmp_path, 40, broken=0, floor_broken=0, fixed=8)["verdict"] == "REVIEW"


def test_no_flips_on_a_large_set_ships(tmp_path):
    assert _exact(tmp_path, 600)["verdict"] == "SHIP"


RANK = {"SHIP": 0, "REVIEW": 1, "BLOCK": 2}


@pytest.mark.parametrize("b,f,fx", [(0, 0, 0), (0, 0, 0.1), (0.02, 0.02, 0.1), (0.1, 0.02, 0.15)])
def test_fewer_items_never_make_ship_easier(tmp_path, b, f, fx):
    verdicts = {n: _exact(tmp_path, n, round(b * n), round(f * n), round(fx * n), tag=f"{b}{f}{fx}")["verdict"]
                for n in (600, 200, 60, 20)}
    ns = sorted(verdicts)
    for small, large in zip(ns, ns[1:]):
        if verdicts[small] == "SHIP":
            assert verdicts[large] == "SHIP", verdicts
    assert verdicts[20] != "SHIP", verdicts
