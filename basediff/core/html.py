"""A single self-contained HTML report (inline CSS, no scripts, no external requests)."""
import html
import json

CSS = """
body{font:14px/1.5 -apple-system,system-ui,"Segoe UI",sans-serif;color:#1d1d1f;max-width:1100px;margin:32px auto;padding:0 20px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:28px 0 8px;border-bottom:1px solid #e5e5e5;padding-bottom:4px}
.muted{color:#6e6e73}.v{display:inline-block;padding:4px 12px;border-radius:6px;font-weight:700;letter-spacing:.04em}
.SHIP{background:#e3f5e8;color:#16692f}.REVIEW{background:#fff4d6;color:#8a5a00}.BLOCK{background:#fde7e7;color:#a11a1a}
.pass{color:#16692f}.borderline{color:#8a5a00}.fail{color:#a11a1a}
.cards{display:flex;gap:12px;flex-wrap:wrap}.card{border:1px solid #e5e5e5;border-radius:8px;padding:10px 14px;min-width:120px}
.card b{display:block;font-size:20px}table{border-collapse:collapse;width:100%}
td,th{text-align:left;padding:5px 8px;border-bottom:1px solid #f0f0f0;vertical-align:top}th{font-weight:600;color:#6e6e73}
pre{margin:0;white-space:pre-wrap;word-break:break-word;font:12px/1.4 ui-monospace,Menlo,monospace}
details{border:1px solid #e5e5e5;border-radius:8px;margin:8px 0;padding:6px 10px}summary{cursor:pointer}
.grid{display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px;margin-top:8px}.grid h4{margin:0 0 4px;font-size:12px;color:#6e6e73}
"""


def _e(x) -> str:
    return html.escape(str(x))


def _show(v) -> str:
    if v is None:
        return "(no answer)"
    return v if isinstance(v, str) else json.dumps(v, indent=1, ensure_ascii=False)


def _examples(title, ids, res, input_key, limit):
    out = [f"<h2>{_e(title)} ({len(ids)})</h2>"]
    if not ids:
        return out + ["<p class=muted>None.</p>"]
    for i in ids[:limit]:
        g = res["gold"][i]
        old_p, old_s = res["old"][i]
        new_p, new_s = res["new"][i]
        bad = [f for f, ok in (new_s.fields if title.startswith("Broken") else old_s.fields).items() if not ok]
        head = f"id {_e(i)}" + (f" &middot; <span class=fail>{_e(', '.join(bad))}</span>" if bad else "")
        inp = g.get(input_key) if input_key else None
        out.append(f"<details><summary>{head}</summary>"
                   + (f"<pre class=muted>{_e(str(inp)[:1500])}</pre>" if inp is not None else "")
                   + "<div class=grid>"
                   + f"<div><h4>gold</h4><pre>{_e(_show(g['__gold__']))}</pre></div>"
                   + f"<div><h4>old</h4><pre>{_e(_show(old_p))}</pre></div>"
                   + f"<div><h4>new</h4><pre>{_e(_show(new_p))}</pre></div></div></details>")
    if len(ids) > limit:
        out.append(f"<p class=muted>{len(ids) - limit} more in the JSON output.</p>")
    return out


def render(res: dict, verdict: dict, *, title="basediff report", input_key=None, limit=200) -> str:
    d, fl = res["diff"], res["floor"]
    c = d["counts"]
    f = d["files"]
    p = [f"<!doctype html><html><head><meta charset=utf-8><title>{_e(title)}</title><style>{CSS}</style></head><body>",
         f"<h1>{_e(title)}</h1><p class=muted>old: {_e(f['old']['path'])} &middot; new: {_e(f['new']['path'])} "
         f"&middot; gold: {_e(f['gold']['path'])} &middot; scorer: {_e(f['scorer'])}</p>",
         f"<p><span class='v {verdict['verdict']}'>{verdict['verdict']}</span></p><table>"]
    for name, ch in verdict["checks"].items():
        p.append(f"<tr><td>{_e(name)}</td><td class={ch['status']}>{ch['status']}</td><td>{_e(ch['detail'])}</td></tr>")
    a = d["acc_diff"]
    cards = [("items", d["n"]), ("old accuracy", f"{d['old_acc']:.1%}"), ("new accuracy", f"{d['new_acc']:.1%}"),
             ("change [95% CI]", f"{a['diff']:+.1%} [{a['lo']:+.1%}, {a['hi']:+.1%}]"),
             ("fixed", c.get("fix", 0)),
             ("broken", f"{c.get('flip', 0)} ({d['flip_rate_of_right']:.1%} of old-right)"),
             ("same mistake", f"{d['inherited']:.0%} of old errors")]
    if fl:
        cards.append(("seed floor broken", f"{fl['flip_rate']:.1%}"))
    p.append("</table><h2>Summary</h2><div class=cards>"
             + "".join(f"<div class=card><span class=muted>{_e(k)}</span><b>{_e(v)}</b></div>" for k, v in cards)
             + f"</div><p class=muted>McNemar p = {d['mcnemar_p']:.3g}. Broken rate is {d['flip_rate']:.1%} of all items "
             f"[{d['flip_ci'][0]:.1%}, {d['flip_ci'][1]:.1%}].</p>")
    if d["flip_fields"]:
        p.append("<h2>What broke (parts wrong in broken items)</h2><table><tr><th>part</th><th>items</th></tr>"
                 + "".join(f"<tr><td>{_e(k)}</td><td>{v}</td></tr>"
                           for k, v in sorted(d["flip_fields"].items(), key=lambda kv: -kv[1])) + "</table>")
    if d["slices"]:
        p.append("<h2>Slices</h2><table><tr><th>slice</th><th>n</th><th>old acc</th><th>new acc</th>"
                 "<th>broken</th><th>broken rate [95% CI]</th><th>fixed</th></tr>")
        for name, s in d["slices"].items():
            p.append(f"<tr><td>{_e(name)}</td><td>{s['n']}</td><td>{s['old_acc']:.1%}</td><td>{s['new_acc']:.1%}</td>"
                     f"<td>{s['flips']}</td><td>{s['flip_rate']:.1%} [{s['flip_ci'][0]:.1%}, {s['flip_ci'][1]:.1%}]</td>"
                     f"<td>{s['fixes']}</td></tr>")
        p.append("</table>")
    p += _examples("Broken: old right, new wrong", d["flip_ids"], res, input_key, limit)
    p += _examples("Fixed: old wrong, new right", d["fix_ids"], res, input_key, limit)
    p.append("<p class=muted>Generated locally by basediff.</p></body></html>")
    return "\n".join(p)
