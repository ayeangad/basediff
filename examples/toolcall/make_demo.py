"""Build a small SYNTHETIC tool-calling demo for `basediff compare` (standard library only).

Not real model outputs: an "old" and a "new" model are simulated with fixed error rates so
the report has something to show. The new model is better overall but worse on
multi-call requests and on unit conversion, the kind of regression accuracy hides.
Predictions are raw model text, as a Qwen model writes it: the old model in Qwen's
<tool_call> JSON blocks, the new one in the qwen3_coder XML form.

    python examples/toolcall/make_demo.py      # writes gold/old/old_seed2/new .jsonl here
"""
import json
import random
from pathlib import Path

CITIES = ["Pune", "Mumbai", "Bengaluru", "Delhi", "Chennai", "Lucknow", "Kolkata", "Jaipur"]
OUT = Path(__file__).parent


def item(i, rng):
    kind = rng.choice(["weather", "weather", "convert", "multi", "reminder"])
    city = rng.choice(CITIES)
    if kind == "weather":
        q, calls = f"What's the weather in {city}?", [{"name": "get_weather", "arguments": {"city": city}}]
    elif kind == "convert":
        f = rng.randint(50, 105)
        q = f"Convert {f}°F to Celsius"
        calls = [{"name": "convert_temperature", "arguments": {"value": f, "from": "F", "to": "C"}}]
    elif kind == "multi":
        q = f"Weather in {city} and the local time there?"
        calls = [{"name": "get_weather", "arguments": {"city": city}},
                 {"name": "get_time", "arguments": {"city": city}}]
    else:
        h = rng.randint(1, 12)
        q = f"Remind me to call mom in {h} hours"
        calls = [{"name": "set_reminder", "arguments": {"text": "call mom", "in_hours": h}}]
    return {"id": i, "input": q, "kind": kind, "gold": calls}


def corrupt(calls, kind, rng):
    calls = json.loads(json.dumps(calls))
    if kind == "multi" and rng.random() < 0.6:
        return calls[:1]  # forgets the second call
    if kind == "convert":
        calls[0]["arguments"]["from"], calls[0]["arguments"]["to"] = "C", "F"  # swaps the units
        return calls
    if kind in ("weather", "multi"):
        calls[0]["arguments"]["city"] = rng.choice(CITIES)
        return calls
    calls[0]["name"] = "create_event"  # wrong tool
    return calls


def as_json_blocks(calls):
    return "\n".join(f"<tool_call>\n{json.dumps(c)}\n</tool_call>" for c in calls)


def as_xml(calls):
    out = []
    for c in calls:
        params = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in c["arguments"].items())
        out.append(f"<tool_call>\n<function={c['name']}>\n{params}</function>\n</tool_call>")
    return "\n".join(out)


def model(items, err, seed, fmt=as_json_blocks):
    rng = random.Random(seed)
    return [{"id": it["id"],
             "pred": fmt(corrupt(it["gold"], it["kind"], rng) if rng.random() < err[it["kind"]] else it["gold"])}
            for it in items]


def retrain(old, items, err, seed, redraw=0.05):
    """Same recipe, another seed: mostly the same answers, a few items re-drawn."""
    rng = random.Random(seed)
    fresh = model(items, err, seed + 100)
    return [f if rng.random() < redraw else o for o, f in zip(old, fresh)]


def main():
    rng = random.Random(0)
    items = [item(i, rng) for i in range(400)]
    old_err = {"weather": 0.15, "convert": 0.10, "multi": 0.20, "reminder": 0.20}
    new_err = {"weather": 0.04, "convert": 0.22, "multi": 0.35, "reminder": 0.05}
    old = model(items, old_err, 1)
    files = {"gold": items, "old": old, "old_seed2": retrain(old, items, old_err, 2), "new": model(items, new_err, 3, as_xml)}
    for name, rows in files.items():
        (OUT / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"wrote {', '.join(files)} ({len(items)} items) to {OUT}")


if __name__ == "__main__":
    main()
