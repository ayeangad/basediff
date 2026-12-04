"""Reading prediction and gold files (JSONL, JSON array or CSV) with flexible key names."""
import csv
import json
from pathlib import Path

GOLD_KEYS = ["gold", "expected", "label", "target", "answer", "output"]
PRED_KEYS = ["pred", "prediction", "response", "completion", "output", "answer", "raw", "text", "content"]
POSITION = "__position__"  # pseudo id when no file has ids: rows are matched by order


class BasediffError(Exception):
    """A problem with the inputs or options. The CLI prints it and exits 64,
    never 0/1/2, so a usage mistake cannot be read as a verdict."""


def read_rows(path) -> list[dict]:
    """Rows from a .csv/.tsv file, a JSON array of objects, or JSONL (one object per line).
    Each row gets `__line__` (line or row number) for error messages."""
    p = Path(path)
    if not p.exists():
        raise BasediffError(f"{path}: file not found")
    text = p.read_text(encoding="utf-8-sig")
    if p.suffix.lower() in (".csv", ".tsv"):
        reader = csv.DictReader(text.splitlines(), delimiter="\t" if p.suffix.lower() == ".tsv" else ",")
        rows = [dict(r, __line__=i) for i, r in enumerate(reader, 2)]
    elif text.lstrip().startswith("["):
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise BasediffError(f"{path}: not a valid JSON array ({e.msg}, line {e.lineno})") from None
        if not all(isinstance(r, dict) for r in data):
            raise BasediffError(f"{path}: the JSON array must hold objects")
        rows = [dict(r, __line__=i) for i, r in enumerate(data, 1)]
    else:
        rows = []
        for i, line in enumerate(text.splitlines(), 1):
            if line.strip():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError as e:
                    hint = " (CSV files need a .csv extension)" if "," in line and i == 1 else ""
                    raise BasediffError(f"{path}:{i}: not valid JSON ({e.msg}){hint}") from None
                if not isinstance(r, dict):
                    raise BasediffError(f"{path}:{i}: each line must be a JSON object")
                r["__line__"] = i
                rows.append(r)
    if not rows:
        raise BasediffError(f"{path}: no rows")
    return rows


read_jsonl = read_rows  # older name


def _keys(row: dict) -> str:
    return ", ".join(k for k in row if not k.startswith("__"))


def pick_key(rows: list[dict], wanted: str | None, candidates: list[str], what: str, path,
             required: bool = True) -> str | None:
    """The key holding the answer: the one asked for, else the first candidate present.
    Every row must have it."""
    if wanted:
        key = wanted
    else:
        key = next((k for k in candidates if k in rows[0]), None)
        if key is None:
            if not required:
                return None
            raise BasediffError(f"{path}: cannot find the {what} answer; pass --{what}-key (keys: {_keys(rows[0])})")
    for r in rows:
        if key not in r:
            raise BasediffError(f"{path}:{r['__line__']}: no '{key}' key (keys: {_keys(r)})")
    return key


def has_ids(rows: list[dict], id_key: str, path) -> bool:
    n = sum(id_key in r for r in rows)
    if 0 < n < len(rows):
        r = next(r for r in rows if id_key not in r)
        raise BasediffError(f"{path}:{r['__line__']}: no '{id_key}' key, but other rows have one")
    return n > 0


def by_id(rows: list[dict], id_key: str, path) -> dict:
    """Rows keyed by id, compared as strings (3000 and "3000" match). With
    id_key == POSITION, rows are keyed by their order (1, 2, 3, ...)."""
    out = {}
    for pos, r in enumerate(rows, 1):
        if id_key == POSITION:
            out[str(pos)] = r
            continue
        if id_key not in r:
            raise BasediffError(f"{path}:{r['__line__']}: no '{id_key}' key; pass --id-key")
        i = str(r[id_key])
        if i in out:
            raise BasediffError(f"{path}:{r['__line__']}: duplicate id {i!r}")
        out[i] = r
    return out
