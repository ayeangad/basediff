"""Reading prediction and gold JSONL files with flexible key names."""
import json
from pathlib import Path

GOLD_KEYS = ["gold", "expected", "label", "target", "answer", "output"]
PRED_KEYS = ["pred", "prediction", "response", "completion", "output", "answer", "raw"]


class BasediffError(Exception):
    """A problem with the inputs or options. The CLI prints it and exits 64,
    never 0/1/2, so a usage mistake cannot be read as a verdict."""


def read_jsonl(path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        raise BasediffError(f"{path}: file not found")
    rows = []
    for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                r = json.loads(line)
            except json.JSONDecodeError as e:
                raise BasediffError(f"{path}:{i}: not valid JSON ({e.msg})") from None
            if not isinstance(r, dict):
                raise BasediffError(f"{path}:{i}: each line must be a JSON object")
            r["__line__"] = i
            rows.append(r)
    if not rows:
        raise BasediffError(f"{path}: no rows")
    return rows


def pick_key(rows: list[dict], wanted: str | None, candidates: list[str], what: str, path) -> str:
    """The key holding the answer: the one asked for, else the first candidate present.
    Every row must have it."""
    if wanted:
        key = wanted
    else:
        key = next((k for k in candidates if k in rows[0]), None)
        if key is None:
            keys = ", ".join(k for k in rows[0] if k != "__line__")
            raise BasediffError(f"{path}: cannot find the {what} answer; pass --{what}-key (keys: {keys})")
    for r in rows:
        if key not in r:
            raise BasediffError(f"{path}:{r['__line__']}: no '{key}' key")
    return key


def by_id(rows: list[dict], id_key: str, path) -> dict:
    """Rows keyed by id. Ids are compared as strings, so 3000 and "3000" match."""
    out = {}
    for r in rows:
        if id_key not in r:
            raise BasediffError(f"{path}:{r['__line__']}: no '{id_key}' key; pass --id-key")
        i = str(r[id_key])
        if i in out:
            raise BasediffError(f"{path}:{r['__line__']}: duplicate id {i!r}")
        out[i] = r
    return out
