"""Reports: one self-contained HTML page and a Markdown summary.

The HTML page makes no network requests (inline CSS and a few lines of inline script
for the filters, no fonts, images or CDNs) and escapes every model input and output.
"""
import datetime
import html
import json

from basediff import __version__

CSS = """
body{font:14px/1.5 -apple-system,system-ui,"Segoe UI",sans-serif;color:#1d1d1f;max-width:1120px;margin:32px auto;padding:0 20px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:28px 0 8px;border-bottom:1px solid #e5e5e5;padding-bottom:4px}
.muted{color:#6e6e73}.v{display:inline-block;padding:4px 12px;border-radius:6px;font-weight:700;letter-spacing:.04em}
.SHIP{background:#e3f5e8;color:#16692f}.REVIEW{background:#fff4d6;color:#8a5a00}.BLOCK{background:#fde7e7;color:#a11a1a}
.pass{color:#16692f}.borderline{color:#8a5a00}.fail{color:#a11a1a}
.cards{display:flex;gap:12px;flex-wrap:wrap}.card{border:1px solid #e5e5e5;border-radius:8px;padding:10px 14px;min-width:120px}
.card b{display:block;font-size:20px}table{border-collapse:collapse;width:100%}
td,th{text-align:left;padding:5px 8px;border-bottom:1px solid #f0f0f0;vertical-align:top}th{font-weight:600;color:#6e6e73}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
pre{margin:0;white-space:pre-wrap;word-break:break-word;font:12px/1.4 ui-monospace,Menlo,monospace}
details.ex{border:1px solid #e5e5e5;border-radius:8px;margin:6px 0;padding:6px 10px}summary{cursor:pointer}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:8px}.grid h4{margin:0 0 4px;font-size:12px;color:#6e6e73}
.tag{display:inline-block;font-size:12px;padding:0 6px;border-radius:4px;background:#f2f2f4;margin-left:4px}
.flip .tag.k{background:#fde7e7;color:#a11a1a}.fix .tag.k{background:#e3f5e8;color:#16692f}.same .tag.k{background:#fff4d6;color:#8a5a00}
.bad{background:#fde7e7}.filters{display:flex;gap:10px;align-items:center;margin:8px 0;flex-wrap:wrap}
select{font:inherit;padding:2px 6px}table+table{margin-top:14px}code{font:12px ui-monospace,Menlo,monospace;background:#f2f2f4;padding:0 4px;border-radius:3px}footer{margin-top:40px;font-size:12px}
"""

JS = """
function f(){var k=document.getElementById('fk').value,s=document.getElementById('fs').value,n=0;
document.querySelectorAll('details.ex').forEach(function(e){var ok=(k==''||e.dataset.kind==k)&&(s==''||(' '+e.dataset.slices+' ').indexOf(' '+s+' ')>=0);
e.style.display=ok?'':'none';if(ok)n++;});document.getElementById('fn').textContent=n+' shown';}
"""

KIND = {"flip": ("Broken", "old right, new wrong"), "fix": ("Fixed", "old wrong, new right"),
        "same": ("Same mistake", "both wrong with the same answer")}


def _e(x) -> str:
    return html.escape(str(x), quote=True)


def _code(x) -> str:
    """Escape, then show `backticked` names as code."""
    import re
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", _e(x))


def _show(v) -> str:
    if v is None:
        return "(no answer)"
    return v if isinstance(v, str) else json.dumps(v, indent=1, ensure_ascii=False)


def _check_rows(v):
    return "".join(f"<tr><td>{_e(n)}</td><td class={_e(c['status'])}>{_e(c['status'])}</td><td>{_code(c['detail'])}</td></tr>"
                   for n, c in v["checks"].items())


def _example(i, kind, res, members, input_key):
    g = res["gold"][i]
    old_p, old_s = res["old"][i]
    new_p, new_s = res["new"][i]
    s = new_s if kind == "flip" else old_s
    reason = s.reason or ", ".join(f for f, ok in s.fields.items() if not ok)
    inp = g.get(input_key) if input_key else None
    slices = [n for n, ok in members.items() if ok]
    return (f"<details class='ex {kind}' data-kind='{kind}' data-slices='{_e(' '.join(slices))}'>"
            f"<summary>id {_e(i)}<span class='tag k'>{KIND[kind][0]}</span>"
            + (f"<span class=tag>{_code(reason)}</span>" if reason else "")
            + "".join(f"<span class=tag>{_e(x)}</span>" for x in slices[:4]) + "</summary>"
            + (f"<pre class=muted>{_e(str(inp)[:2000])}</pre>" if inp is not None else "")
            + "<div class=grid>"
            + f"<div><h4>expected</h4><pre>{_e(_show(g['__gold__']))}</pre></div>"
            + f"<div{' class=bad' if not old_s.correct else ''}><h4>old</h4><pre>{_e(_show(old_p))}</pre></div>"
            + f"<div{' class=bad' if not new_s.correct else ''}><h4>new</h4><pre>{_e(_show(new_p))}</pre></div>"
            + "</div></details>")


def render_html(res: dict, v: dict, where: list, *, title="basediff report", input_key=None, limit=200) -> str:
    d, fl, f = res["diff"], res["floor"], res["diff"]["files"]
    c, a = d["counts"], d["acc_diff"]
    p = [f"<!doctype html><html><head><meta charset=utf-8><meta name=viewport content='width=device-width'>"
         f"<title>{_e(title)}</title><style>{CSS}</style></head><body>",
         f"<h1>{_e(title)}</h1><p class=muted>old: {_e(f['old']['path'])} &middot; new: {_e(f['new']['path'])}</p>",
         f"<p><span class='v {_e(v['verdict'])}'>{_e(v['verdict'])}</span></p><table>{_check_rows(v)}</table>"]
    cards = [("items", d["n"]), ("old accuracy", f"{d['old_acc']:.1%}"), ("new accuracy", f"{d['new_acc']:.1%}"),
             ("change [95% CI]", f"{a['diff']:+.1%} [{a['lo']:+.1%}, {a['hi']:+.1%}]"), ("fixed", c.get("fix", 0)),
             ("broken", f"{c.get('flip', 0)} ({d['flip_rate']:.1%})"),
             ("same mistake", f"{d['inherited']:.0%} of old errors")]
    if fl:
        cards.append(("floor broken", f"{fl['counts'].get('flip', 0)} ({fl['flip_rate']:.1%})"))
    p.append("<h2>Counts</h2><div class=cards>"
             + "".join(f"<div class=card><span class=muted>{_e(k)}</span><b>{_e(x)}</b></div>" for k, x in cards)
             + f"</div><p class=muted>Broken is {d['flip_rate_of_right']:.1%} of the {d['old_right']} items the old "
               f"model got right. McNemar p = {d['mcnemar_p']:.3g}.</p>")
    if where or d.get("flip_reasons") or d["flip_fields"]:
        p.append("<h2>Where it breaks</h2>")
        if where:
            p.append("<table><tr><th>slice</th><th class=num>broken</th><th class=num>rate</th>"
                     "<th class=num>elsewhere</th><th class=num>Holm p</th></tr>"
                     + "".join(f"<tr><td>{_e(w['slice'])}</td><td class=num>{w['flips']}/{w['n']}</td>"
                               f"<td class=num>{w['rate']:.1%}</td><td class=num>{w['rest_rate']:.1%}</td>"
                               f"<td class=num>{w['p_holm']:.2g}</td></tr>" for w in where) + "</table>")
        why = d.get("flip_reasons") or d["flip_fields"]
        label = "reason" if d.get("flip_reasons") else "part wrong"
        p.append(f"<table><tr><th>{label}</th><th class=num>broken items</th></tr>"
                 + "".join(f"<tr><td>{_code(k)}</td><td class=num>{x}</td></tr>"
                           for k, x in sorted(why.items(), key=lambda kv: -kv[1])) + "</table>")
    if d["slices"]:
        p.append("<h2>Slices</h2><table><tr><th>slice</th><th class=num>n</th><th class=num>old acc</th>"
                 "<th class=num>new acc</th><th class=num>broken</th><th class=num>broken rate [95% CI]</th>"
                 "<th class=num>fixed</th><th>gate</th></tr>")
        gs = v["checks"].get("slices", {}).get("per_slice", {})
        for name, s in d["slices"].items():
            st = gs.get(name, {}).get("status", "")
            p.append(f"<tr><td>{_e(name)}</td><td class=num>{s['n']}</td><td class=num>{s['old_acc']:.1%}</td>"
                     f"<td class=num>{s['new_acc']:.1%}</td><td class=num>{s['flips']}</td>"
                     f"<td class=num>{s['flip_rate']:.1%} [{s['flip_ci'][0]:.1%}, {s['flip_ci'][1]:.1%}]</td>"
                     f"<td class=num>{s['fixes']}</td><td class={_e(st)}>{_e(st)}</td></tr>")
        p.append("</table>")
    groups = [("flip", d["flip_ids"]), ("fix", d["fix_ids"]), ("same", d.get("same_ids", []))]
    members = {}
    for i in res["gold"]:
        members[i] = {n: i in s["ids"] for n, s in d["slices"].items()}
    capped = [f"{KIND[k][0].lower()}: showing {limit} of {len(ids)}" for k, ids in groups if len(ids) > limit]
    p.append("<h2>Examples</h2><div class=filters><label>kind <select id=fk onchange=f()><option value=''>all</option>"
             + "".join(f"<option value={k}>{KIND[k][0]} ({len(ids)})</option>" for k, ids in groups)
             + "</select></label>"
             + ("<label>slice <select id=fs onchange=f()><option value=''>all</option>"
                + "".join(f"<option value='{_e(n)}'>{_e(n)}</option>" for n in d["slices"]) + "</select></label>"
                if d["slices"] else "<input type=hidden id=fs value=''>")
             + "<span id=fn class=muted></span></div>"
             + (f"<p class=muted>Capped ({_e('; '.join(capped))}); all ids are in the JSON output.</p>" if capped else ""))
    for k, ids in groups:
        p += [_example(i, k, res, members[i], input_key) for i in ids[:limit]]
    if not any(ids for _, ids in groups):
        p.append("<p class=muted>No broken, fixed or repeated-mistake items.</p>")
    stamp = datetime.date.today().isoformat()
    p.append(f"<footer class=muted>basediff {__version__} &middot; scorer {_e(f['scorer'])} &middot; "
             f"gold {_e(f['gold']['path'])} &middot; old {_e(f['old']['path'])} &middot; new {_e(f['new']['path'])}"
             + (f" &middot; floor {_e(f['floor']['path'])}" if f.get("floor") else "")
             + f" &middot; {stamp} &middot; generated locally</footer><script>{JS}f();</script></body></html>")
    return "\n".join(p)


def render_md(res: dict, v: dict, where: list, *, title="basediff report") -> str:
    d, fl = res["diff"], res["floor"]
    c, a = d["counts"], d["acc_diff"]
    out = [f"### {title}: **{v['verdict']}**", "",
           "| check | status | detail |", "|---|---|---|"]
    out += [f"| {n} | {ch['status']} | {ch['detail']} |" for n, ch in v["checks"].items()]
    out += ["", f"- items: {d['n']}; accuracy {d['old_acc']:.1%} → {d['new_acc']:.1%} "
                f"({a['diff']:+.1%}, 95% CI {a['lo']:+.1%} to {a['hi']:+.1%})",
            f"- fixed {c.get('fix', 0)}, broken {c.get('flip', 0)} ({d['flip_rate']:.1%} of all; "
            f"{d['flip_rate_of_right']:.1%} of the {d['old_right']} the old model got right)",
            f"- same mistake: {d['inherited']:.0%} of the old model's mistakes"]
    if fl:
        out.append(f"- floor: {fl['counts'].get('flip', 0)} broken ({fl['flip_rate']:.1%})")
    why = d.get("flip_reasons") or d["flip_fields"]
    if why:
        out.append("- why it broke: " + "; ".join(f"{k} ({x})" for k, x in sorted(why.items(), key=lambda kv: -kv[1])[:5]))
    for w in where:
        out.append(f"- where: `{w['slice']}` {w['flips']}/{w['n']} broken ({w['rate']:.1%} vs {w['rest_rate']:.1%} elsewhere)")
    out += ["", f"<sub>basediff {__version__}, scorer {d['files']['scorer']}</sub>", ""]
    return "\n".join(out)
