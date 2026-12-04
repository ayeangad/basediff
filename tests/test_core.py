"""Task-agnostic `basediff compare`: scorers, key detection, slices and the CLI."""
import json

import pytest

from basediff.cli import main
from basediff.core import compare_files
from basediff.core.scorers import json_fields, load_scorer, norm, normalized, tool_call


def write(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


def test_norm_numbers_case_and_leading_zeros():
    assert norm("1,200.50") == norm(1200.5) == 1200.5
    assert norm("  Hello   World ") == "hello world"
    assert norm("0042") == "0042" and norm("0042") != norm("42")
    assert norm("TRUE") is True


def test_normalized_scorer():
    assert normalized("Paris ", "paris").correct
    assert not normalized(None, "paris").correct


def test_json_fields_from_raw_text_with_breakdown():
    s = json_fields(["a", "b"])('<think>x</think>```json\n{"a": "1", "b": 2, "c": 9}\n```', {"a": 1, "b": 3})
    assert not s.correct and s.fields == {"a": True, "b": False}


def test_tool_call_shapes_and_order():
    gold = [{"name": "get_weather", "arguments": {"city": "Pune"}}, {"name": "get_time", "arguments": {}}]
    openai = {"tool_calls": [{"type": "function", "function": {"name": "get_time", "arguments": "{}"}},
                             {"type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"pune\"}"}}]}
    assert tool_call(openai, gold).correct  # order-insensitive, args normalised
    wrong_arg = [{"name": "get_weather", "arguments": {"city": "Mumbai"}}, {"name": "get_time", "arguments": {}}]
    s = tool_call(wrong_arg, gold)
    assert not s.correct and s.fields == {"name": True, "arguments": False}
    assert tool_call("not a call", gold).fields == {"name": False, "arguments": False}


def test_custom_scorer_from_file(tmp_path):
    f = tmp_path / "myscore.py"
    f.write_text("def score(pred, gold):\n    return {'starts': str(pred)[:1] == str(gold)[:1]}\n")
    s = load_scorer(f"{f}:score")
    assert s("apple", "avocado").correct and not s("pear", "avocado").correct


def test_compare_counts_missing_and_slices(tmp_path):
    gold = write(tmp_path / "g.jsonl", [{"id": i, "answer": "x", "lang": "en" if i < 3 else "hi"} for i in range(5)])
    old = write(tmp_path / "o.jsonl", [{"id": 0, "output": "x"}, {"id": 1, "output": "x"}, {"id": 2, "output": "y"},
                                       {"id": 3, "output": "y"}, {"id": 4, "output": "z"}])
    new = write(tmp_path / "n.jsonl", [{"id": 0, "output": "x"}, {"id": 1, "output": "q"}, {"id": 2, "output": "x"},
                                       {"id": 3, "output": "y"}])  # id 4 missing -> wrong
    d = compare_files(old, new, gold, slice_by=["lang"])["diff"]
    assert d["counts"] == {"both_right": 1, "flip": 1, "fix": 1, "both_wrong_same": 1, "both_wrong_diff": 1}
    assert d["files"]["new"]["missing"] == 1
    assert d["slices"]["lang=en"]["flips"] == 1 and d["slices"]["lang=hi"]["n"] == 2


def test_cli_exit_code_and_outputs(tmp_path):
    gold = write(tmp_path / "g.jsonl", [{"id": i, "gold": "a"} for i in range(40)])
    old = write(tmp_path / "o.jsonl", [{"id": i, "pred": "a"} for i in range(40)])
    new = write(tmp_path / "n.jsonl", [{"id": i, "pred": "a" if i % 2 else "b"} for i in range(40)])
    out, html = tmp_path / "d.json", tmp_path / "r.html"
    rc = main(["compare", str(old), str(new), "--gold", str(gold), "--out", str(out), "--html", str(html),
               "--fail-on", "block"])
    assert rc == 1 and json.loads(out.read_text())["verdict"]["verdict"] == "BLOCK"
    page = html.read_text()
    assert "Broken: old right, new wrong (20)" in page and "http" not in page.split("</style>")[0]
    assert main(["compare", str(old), str(old), "--gold", str(gold)]) == 0


def test_bad_key_is_a_clear_error(tmp_path):
    gold = write(tmp_path / "g.jsonl", [{"id": 0, "weird": "a"}])
    with pytest.raises(SystemExit, match="--gold-key"):
        compare_files(gold, gold, gold)
