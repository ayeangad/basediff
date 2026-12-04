"""Reading prediction and gold JSONL files with flexible key names."""
import json
from pathlib import Path

GOLD_KEYS = ["gold", "output", "answer", "label", "expected", "target"]
PRED_KEYS = ["pred", "prediction", "output", "answer", "response", "completion", "raw"]


def read_jsonl(path) -> list[dict]:
    rows = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise SystemExit(f"{path}:{i}: not valid JSON ({e.msg})") from None
    if not rows:
        raise SystemExit(f"{path}: no rows")
    return rows


def pick_key(rows: list[dict], wanted: str | None, candidates: list[str], what: str, path) -> str:
    """The key holding the answer: the one asked for, else the first candidate present."""
    if wanted:
        if wanted not in rows[0]:
            raise SystemExit(f"{path}: no '{wanted}' key in the first row (keys: {', '.join(rows[0])})")
        return wanted
    for k in candidates:
        if k in rows[0]:
            return k
    raise SystemExit(f"{path}: cannot find the {what}; pass --{what}-key (keys: {', '.join(rows[0])})")


def by_id(rows: list[dict], id_key: str, path) -> dict:
    out = {}
    for r in rows:
        if id_key not in r:
            raise SystemExit(f"{path}: a row has no '{id_key}' key; pass --id-key")
        if r[id_key] in out:
            raise SystemExit(f"{path}: duplicate id {r[id_key]!r}")
        out[r[id_key]] = r
    return out
