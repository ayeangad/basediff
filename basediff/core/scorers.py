"""Scorers: decide whether one prediction matches its gold answer.

A scorer is `fn(pred, gold, row) -> Score`; `pred` is None when the model gave no answer
and `row` is the whole prediction row. Built in:
  exact        whitespace-trimmed string equality (case-sensitive)
  normalized   case-, whitespace- and edge-punctuation-insensitive ("Paris." equals "paris");
               "5" equals 5 and "true" equals true
  json-fields  gold is a JSON object; every field (or --fields) must match; says which field broke
  tool-call    function calls: OpenAI shape, plain {"name", "arguments"}, Qwen <tool_call> JSON
               blocks or the qwen3_coder XML form; one or many, order-insensitive; says why
               (no call, wrong tool, missing / extra argument, wrong value in an argument)
  contains     the gold answer appears inside the prediction, after the same normalising
               ("The capital is Paris." contains "paris")
  given        the prediction row already carries `correct: true/false` (an LLM judge,
               unit tests, human review); no gold needed
Custom: "path/to/file.py:fn" or "package.module:fn", fn(pred, gold) returning a bool,
a dict of part -> bool (all must be true), or a Score.
--strict-types turns off type coercion ("5" no longer equals 5) for normalized,
json-fields and tool-call.
"""
import importlib
import importlib.util
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from basediff.core.io import BasediffError


@dataclass
class Score:
    correct: bool
    fields: dict = field(default_factory=dict)  # per-part correctness: "what broke"
    canonical: object = None  # normalised prediction, to tell same vs different mistakes
    reason: str | None = None  # one-line reason when wrong


# --- normalisation -----------------------------------------------------------
_NUM = re.compile(r"^[+-]?(\d{1,3}(,\d{3})+|\d+)(\.\d+)?$")
_THINK = re.compile(r"<think>.*?</think>", re.S)


def norm(v, strict: bool = False):
    """Light, task-agnostic normalisation, applied recursively. Strings are
    whitespace-collapsed and case-folded; unless strict, numeric and true/false
    strings become numbers and booleans."""
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)):
        return round(float(v), 6)
    if isinstance(v, str):
        s = " ".join(v.split())
        if not strict:
            if s.lower() in ("true", "false"):
                return s.lower() == "true"
            # numbers as numbers, but keep codes with leading zeros ("0042") as text
            if _NUM.match(s) and not re.match(r"^[+-]?0\d", s):
                return round(float(s.replace(",", "")), 6)
        return s.casefold()
    if isinstance(v, dict):
        return {str(k): norm(x, strict) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [norm(x, strict) for x in v]
    return v


def json_values(text: str) -> list:
    """Every top-level JSON object or array in a model's raw text, in order
    (non-greedy: two objects are two values, not one broken one)."""
    s = _THINK.sub("", text)
    dec = json.JSONDecoder()
    out, i = [], 0
    while i < len(s):
        if s[i] in "{[":
            try:
                v, end = dec.raw_decode(s, i)
                out.append(v)
                i = end
                continue
            except json.JSONDecodeError:
                pass
        i += 1
    return out


def parse_json(v):
    """One JSON value from a model's raw text (strips <think> blocks and ``` fences)."""
    if not isinstance(v, str):
        return v
    s = _THINK.sub("", v).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        vals = json_values(s)
        return vals[0] if vals else None


def _key(v) -> str:
    return json.dumps(v, sort_keys=True, ensure_ascii=False)


# --- built-in scorers ----------------------------------------------------------
def exact(pred, gold, row=None) -> Score:
    p = None if pred is None else str(pred).strip()
    ok = p == str(gold).strip()
    return Score(ok, canonical=p, reason=None if ok else ("no answer" if p is None else "different text"))


_EDGE = " \t\n.,;:!?\"'`*"


def norm_text(v, strict=False):
    """norm() plus, for a plain text answer, no punctuation or quotes around it."""
    if isinstance(v, str):
        v = v.strip(_EDGE) or v
    return norm(v, strict)


def normalized_scorer(strict=False):
    def normalized(pred, gold, row=None) -> Score:
        p = None if pred is None else norm_text(pred, strict)
        ok = p is not None and p == norm_text(gold, strict)
        return Score(ok, canonical=None if p is None else _key(p),
                     reason=None if ok else ("no answer" if p is None else "different answer"))
    return normalized


normalized = normalized_scorer()


def json_fields(fields: list[str] | None = None, strict=False):
    def score(pred, gold, row=None) -> Score:
        g = parse_json(gold)
        if not isinstance(g, dict):
            raise BasediffError(f"json-fields: gold is not a JSON object: {str(gold)[:80]}")
        names = fields or list(g)
        p = parse_json(pred) if pred is not None else None
        if not isinstance(p, dict):
            return Score(False, {f: False for f in names}, None, "no answer" if pred is None else "not a JSON object")
        res = {f: f in p and norm(p[f], strict) == norm(g.get(f), strict) for f in names}
        bad = [f for f, ok in res.items() if not ok]
        reason = None if not bad else (f"missing `{bad[0]}`" if bad[0] not in p else f"wrong `{bad[0]}`")
        return Score(not bad, res, _key({f: norm(p.get(f), strict) for f in names}), reason)
    return score


_TOOL_BLOCK = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.S)
_XML_FN = re.compile(r"<function=([^>\s]+)\s*>(.*?)(?:</function>|$)", re.S)
_XML_PARAM = re.compile(r"<parameter=([^>\s]+)\s*>(.*?)</parameter>", re.S)


def _xml_value(text: str):
    t = text.strip("\n")
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        return t


def _raw_calls(v) -> list | None:
    """Calls as a list of dicts, from structured data or a model's raw text."""
    if isinstance(v, str):
        s = _THINK.sub("", v)
        blocks = _TOOL_BLOCK.findall(s) if "<tool_call>" in s else None
        found = []
        for body in blocks if blocks is not None else [s]:
            xml = _XML_FN.findall(body)
            if xml:
                found += [{"name": n, "arguments": {k: _xml_value(x) for k, x in _XML_PARAM.findall(b)}} for n, b in xml]
            else:
                vals = json_values(body)
                for val in vals:
                    found += val if isinstance(val, list) else [val]
        v = found if found else None
    if isinstance(v, dict) and "tool_calls" in v:
        v = v["tool_calls"]
    if isinstance(v, dict):
        v = [v]
    return v if isinstance(v, list) else None


def calls(v, strict=False) -> list | None:
    """[(name, normalised args)] or None if no readable call."""
    raw = _raw_calls(v)
    if raw is None:
        return None
    out = []
    for c in raw:
        if not isinstance(c, dict):
            return None
        c = c.get("function", c)
        name = c.get("name")
        args = c.get("arguments", c.get("parameters", {}))
        if isinstance(args, str):
            args = parse_json(args) if args.strip() else {}
        if name is None or not isinstance(args, dict):
            return None
        out.append((str(name).strip(), norm(args, strict)))
    return out


def _explain(p: list, g: list) -> tuple[str | None, dict]:
    """Why predicted calls differ from gold: the first concrete problem, and per-part results."""
    left_p = Counter(_key(c) for c in p)
    left_g = Counter(_key(c) for c in g)
    common = left_p & left_g
    rest_p = [c for c in p if not _take(common, left_p, c)]
    rest_g = [c for c in g if not _take(common, left_g, c)]
    parts = {"call": True, "tool": sorted(n for n, _ in p) == sorted(n for n, _ in g)}
    reasons = []
    for gn, ga in rest_g:
        match = next((c for c in rest_p if c[0] == gn), None)
        if match is None:
            reasons.append("missing call" if len(p) < len(g) else "wrong tool")
            continue
        rest_p.remove(match)
        pa = match[1]
        for k in ga:
            if k not in pa:
                parts[f"arg {k}"] = False
                reasons.append(f"missing argument `{k}`")
            elif pa[k] != ga[k]:
                parts[f"arg {k}"] = False
                reasons.append(f"wrong value in `{k}`")
        for k in pa:
            if k not in ga:
                parts[f"arg {k}"] = False
                reasons.append(f"extra argument `{k}`")
    if rest_p and not reasons:
        reasons.append("extra call")
    return (reasons[0] if reasons else None), parts


def _take(common: Counter, left: Counter, c) -> bool:
    """Consume one exact match of call c, if any is left."""
    k = _key(c)
    if common[k] > 0:
        common[k] -= 1
        return True
    return False


def tool_call_scorer(strict=False):
    def tool_call(pred, gold, row=None) -> Score:
        g = calls(gold, strict)
        if g is None:
            raise BasediffError(f"tool-call: cannot read gold call(s): {str(gold)[:80]}")
        p = calls(pred, strict) if pred is not None else None
        if p is None:
            return Score(False, {"call": False}, None, "no answer" if pred is None else "no readable call")
        ok = sorted(_key(c) for c in p) == sorted(_key(c) for c in g)
        if ok:
            return Score(True, {"call": True, "tool": True}, _key(sorted(_key(c) for c in p)))
        reason, parts = _explain(p, g)
        return Score(False, parts, _key(sorted(_key(c) for c in p)), reason)
    return tool_call


tool_call = tool_call_scorer()


def contains_scorer(strict=False):
    def contains(pred, gold, row=None) -> Score:
        if pred is None:
            return Score(False, canonical=None, reason="no answer")
        p, g = norm(pred, strict), norm_text(gold, strict)
        if isinstance(p, str) and not isinstance(g, (dict, list)):
            g = g if isinstance(g, str) else norm_text(str(gold), True)  # 5 -> "5", True -> "true"
            ok = bool(g) and g in p
        else:
            ok = p == g
        return Score(ok, canonical=_key(p), reason=None if ok else "gold not in answer")
    return contains


def given(pred, gold, row=None) -> Score:
    v = (row or {}).get("correct")
    if isinstance(v, str) and v.strip().lower() in ("true", "false", "1", "0", "yes", "no"):
        v = v.strip().lower() in ("true", "1", "yes")  # CSV
    elif isinstance(v, int) and v in (0, 1):
        v = bool(v)
    if not isinstance(v, bool):
        raise BasediffError("given: each prediction row needs `correct` (true/false)")
    return Score(v, canonical=None if pred is None else _key(norm(pred)), reason=None if v else "marked wrong")


# --- loading -------------------------------------------------------------------
def _wrap(fn):
    def score(pred, gold, row=None) -> Score:
        r = fn(pred, gold)
        if isinstance(r, Score):
            return r
        canon = None if pred is None else _key(norm(pred))
        if isinstance(r, dict):
            bad = [k for k, x in r.items() if not x]
            return Score(not bad, {k: bool(x) for k, x in r.items()}, canon, f"wrong `{bad[0]}`" if bad else None)
        return Score(bool(r), canonical=canon)
    return score


SCORERS = ["normalized", "exact", "contains", "json-fields", "tool-call", "given"]


def load_scorer(spec: str, fields: list[str] | None = None, strict_types: bool = False):
    if spec == "exact":
        return exact
    if spec == "normalized":
        return normalized_scorer(strict_types)
    if spec == "json-fields":
        return json_fields(fields, strict_types)
    if spec == "tool-call":
        return tool_call_scorer(strict_types)
    if spec == "contains":
        return contains_scorer(strict_types)
    if spec == "given":
        return given
    if ":" not in spec:
        raise BasediffError(f"unknown scorer '{spec}': use {', '.join(SCORERS)} or file.py:fn")
    target, fn_name = spec.rsplit(":", 1)
    if target.endswith(".py"):
        path = Path(target)
        if not path.exists():
            raise BasediffError(f"scorer file not found: {target}")
        mod_spec = importlib.util.spec_from_file_location(path.stem, path)
        mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod)
    else:
        try:
            mod = importlib.import_module(target)
        except ImportError as e:
            raise BasediffError(f"cannot import scorer module {target}: {e}") from None
    if not hasattr(mod, fn_name):
        raise BasediffError(f"{target} has no function '{fn_name}'")
    return _wrap(getattr(mod, fn_name))
