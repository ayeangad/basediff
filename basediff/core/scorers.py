"""Scorers: decide whether one prediction matches its gold answer.

A scorer is `fn(pred, gold) -> Score`. `pred` is None when the model gave no answer.
Built in:
  exact        whitespace-trimmed string equality (case-sensitive)
  normalized   case- and whitespace-insensitive; numbers compared as numbers
  json-fields  gold is a JSON object; every field (or --fields) must match, per-field breakdown
  tool-call    function calls (OpenAI or plain {"name", "arguments"} shape, one or a list):
               same names and arguments, order-insensitive; breakdown by name / arguments
Custom: "path/to/file.py:fn" or "package.module:fn", returning a bool, or a dict of
field -> bool (all must be true), or a Score.
"""
import importlib
import importlib.util
import json
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Score:
    correct: bool
    fields: dict = field(default_factory=dict)  # per-part correctness, for "what broke"
    canonical: object = None  # normalised prediction, to tell same vs different mistakes


# --- normalisation -----------------------------------------------------------
_NUM = re.compile(r"^[+-]?(\d{1,3}(,\d{3})+|\d+)(\.\d+)?$")
_THINK = re.compile(r"<think>.*?</think>", re.S)


def norm(v):
    """Light, task-agnostic normalisation, applied recursively."""
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)):
        return round(float(v), 6)
    if isinstance(v, str):
        s = " ".join(v.split())
        if s.lower() in ("true", "false"):
            return s.lower() == "true"
        # numbers as numbers, but keep codes with leading zeros ("0042") as text
        if _NUM.match(s) and not re.match(r"^[+-]?0\d", s):
            return round(float(s.replace(",", "")), 6)
        return s.casefold()
    if isinstance(v, dict):
        return {str(k): norm(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [norm(x) for x in v]
    return v


def parse_json(v):
    """A JSON value from a model's raw text (strips <think> blocks and ``` fences)."""
    if not isinstance(v, str):
        return v
    s = _THINK.sub("", v).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    m = re.search(r"(\{.*\}|\[.*\])", s, re.S)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            return None
    return None


def _key(v) -> str:
    return json.dumps(v, sort_keys=True, ensure_ascii=False)


# --- built-in scorers ----------------------------------------------------------
def exact(pred, gold) -> Score:
    p = None if pred is None else str(pred).strip()
    return Score(p == str(gold).strip(), canonical=p)


def normalized(pred, gold) -> Score:
    p = None if pred is None else norm(pred)
    return Score(p is not None and p == norm(gold), canonical=p)


def json_fields(fields: list[str] | None = None):
    def score(pred, gold) -> Score:
        g = parse_json(gold)
        if not isinstance(g, dict):
            raise ValueError(f"json-fields: gold is not a JSON object: {str(gold)[:80]}")
        names = fields or list(g)
        p = parse_json(pred) if pred is not None else None
        if not isinstance(p, dict):
            return Score(False, {f: False for f in names}, canonical=None)
        res = {f: f in p and norm(p[f]) == norm(g.get(f)) for f in names}
        return Score(all(res.values()), res, canonical={f: norm(p.get(f)) for f in names})
    return score


def _calls(v) -> list | None:
    """Normalise one call, a list of calls or {"tool_calls": [...]} to [(name, args)]."""
    v = parse_json(v)
    if isinstance(v, dict) and "tool_calls" in v:
        v = v["tool_calls"]
    if isinstance(v, dict):
        v = [v]
    if not isinstance(v, list):
        return None
    out = []
    for c in v:
        if not isinstance(c, dict):
            return None
        c = c.get("function", c)
        name = c.get("name")
        args = c.get("arguments", c.get("parameters", {}))
        if isinstance(args, str):
            args = parse_json(args) if args.strip() else {}
        if name is None or args is None:
            return None
        out.append((str(name).strip(), norm(args)))
    return out


def tool_call(pred, gold) -> Score:
    g = _calls(gold)
    if g is None:
        raise ValueError(f"tool-call: cannot read gold call(s): {str(gold)[:80]}")
    p = _calls(pred) if pred is not None else None
    if p is None:
        return Score(False, {"name": False, "arguments": False}, canonical=None)
    names_ok = sorted(n for n, _ in p) == sorted(n for n, _ in g)
    calls_ok = sorted(_key(c) for c in p) == sorted(_key(c) for c in g)
    return Score(calls_ok, {"name": names_ok, "arguments": calls_ok},
                 canonical=sorted(_key(c) for c in p))


# --- loading -------------------------------------------------------------------
def _wrap(fn):
    def score(pred, gold) -> Score:
        r = fn(pred, gold)
        if isinstance(r, Score):
            return r
        if isinstance(r, dict):
            return Score(all(bool(x) for x in r.values()), {k: bool(x) for k, x in r.items()},
                         canonical=None if pred is None else _key(norm(pred)))
        return Score(bool(r), canonical=None if pred is None else _key(norm(pred)))
    return score


def load_scorer(spec: str, fields: list[str] | None = None):
    builtin = {"exact": exact, "normalized": normalized, "tool-call": tool_call}
    if spec in builtin:
        return builtin[spec]
    if spec == "json-fields":
        return json_fields(fields)
    if ":" not in spec:
        raise SystemExit(f"unknown scorer '{spec}': use exact, normalized, json-fields, tool-call or file.py:fn")
    target, fn_name = spec.rsplit(":", 1)
    if target.endswith(".py"):
        path = Path(target)
        if not path.exists():
            raise SystemExit(f"scorer file not found: {target}")
        mod_spec = importlib.util.spec_from_file_location(path.stem, path)
        mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod)
    else:
        mod = importlib.import_module(target)
    if not hasattr(mod, fn_name):
        raise SystemExit(f"{target} has no function '{fn_name}'")
    return _wrap(getattr(mod, fn_name))
