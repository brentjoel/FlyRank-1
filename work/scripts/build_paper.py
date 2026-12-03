"""Builds docs/index.html (my deployed research paper) from docs/paper_data.json.

Charts and tables come from the JSON, which my capstone notebook writes from the committed
metric files in work/outputs/. Run: python work/scripts/build_paper.py
"""
import json
from html import escape
from pathlib import Path

REPO = "https://github.com/brentjoel/FlyRank-1"
NB = REPO + "/blob/main/work/notebooks/"


def fmt(v, kind):
    if kind == "pct":
        return f"{100 * v:.1f}%"
    if kind == "int":
        return f"{v:,.0f}"
    return f"{v:.3f}"


# ---------------------------------------------------------------- charts (inline SVG)
def grouped_bars(title, cats, series, kind, ymax=None, height=230, note=""):
    """Vertical grouped bars. series = [(name, css_var, [values])]. Native <title> gives hover."""
    W, H = 560, height
    L_, R_, T_, B_ = 52, 12, 14, 34
    pw, ph = W - L_ - R_, H - T_ - B_
    vals = [v for _, _, vs in series for v in vs]
    ymax = ymax or max(vals) * 1.12
    ticks = 4
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{escape(title)}" class="chart">']
    for i in range(ticks + 1):
        y = T_ + ph - ph * i / ticks
        v = ymax * i / ticks
        out.append(f'<line x1="{L_}" x2="{W - R_}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>')
        out.append(f'<text x="{L_ - 8}" y="{y + 4:.1f}" class="tick" text-anchor="end">{fmt(v, kind) if kind != "pct" else f"{100 * v:.0f}%"}</text>')
    gw = pw / len(cats)
    n = len(series)
    bw = min(26, (gw * 0.7 - 2 * (n - 1)) / n)
    for ci, c in enumerate(cats):
        x0 = L_ + gw * ci + (gw - (bw * n + 2 * (n - 1))) / 2
        for si, (name, var, vs) in enumerate(series):
            v = vs[ci]
            h = ph * v / ymax
            x = x0 + si * (bw + 2)
            y = T_ + ph - h
            r = min(4, h / 2)
            # rounded top only, anchored to the baseline
            path = (f"M{x:.1f},{T_ + ph:.1f} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} "
                    f"H{x + bw - r:.1f} Q{x + bw:.1f},{y:.1f} {x + bw:.1f},{y + r:.1f} V{T_ + ph:.1f} Z")
            out.append(f'<path d="{path}" fill="var({var})" class="mark"><title>{escape(name)}, {escape(str(c))}: {fmt(v, kind)}</title></path>')
        out.append(f'<text x="{L_ + gw * ci + gw / 2:.1f}" y="{H - 12}" class="tick" text-anchor="middle">{escape(str(c))}</text>')
    out.append(f'<line x1="{L_}" x2="{W - R_}" y1="{T_ + ph}" y2="{T_ + ph}" class="axis"/>')
    out.append("</svg>")
    legend = "".join(f'<span class="key"><i style="background:var({var})"></i>{escape(name)}</span>'
                     for name, var, _ in series) if n > 1 else ""
    return f'<div class="panel"><div class="panel-title">{escape(title)}</div>{legend and f"<div class=legend>{legend}</div>"}{"".join(out)}{note}</div>'


def hbars(title, labels, values, kind, var="--s1"):
    W = 560
    row = 26
    L_, R_ = 170, 56
    H = row * len(labels) + 8
    pw = W - L_ - R_
    vmax = max(values) * 1.05
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{escape(title)}" class="chart">']
    for i, (lab, v) in enumerate(zip(labels, values)):
        y = 4 + i * row
        w = max(1.5, pw * v / vmax)
        r = min(4, w / 2)
        h = row - 10
        path = f"M{L_},{y} H{L_ + w - r:.1f} Q{L_ + w:.1f},{y} {L_ + w:.1f},{y + r} V{y + h - r} Q{L_ + w:.1f},{y + h} {L_ + w - r:.1f},{y + h} H{L_} Z"
        out.append(f'<text x="{L_ - 8}" y="{y + h / 2 + 4}" class="tick" text-anchor="end">{escape(lab)}</text>')
        out.append(f'<path d="{path}" fill="var({var})" class="mark"><title>{escape(lab)}: {fmt(v, kind)}</title></path>')
        out.append(f'<text x="{L_ + w + 6:.1f}" y="{y + h / 2 + 4}" class="val">{fmt(v, kind)}</text>')
    out.append(f'<line x1="{L_}" x2="{L_}" y1="0" y2="{H}" class="axis"/></svg>')
    return f'<div class="panel"><div class="panel-title">{escape(title)}</div>{"".join(out)}</div>'


def table(headers, rows, cls=""):
    th = "".join(f"<th>{escape(h)}</th>" for h in headers)
    trs = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="tablewrap"><table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table></div>'


def figure(num, body, caption, data_table=None):
    dt = f"<details><summary>Show the numbers</summary>{data_table}</details>" if data_table else ""
    return f'<figure><div class="panels">{body}</div><figcaption><b>Figure {num}.</b> {caption}</figcaption>{dt}</figure>'


# ---------------------------------------------------------------- page
def build(data_path="docs/paper_data.json", out_path="docs/index.html"):
    D = json.load(open(data_path, encoding="utf-8"))
    mar, jun = D["march"], D["june"]
    Ks = [50, 100, 500, 1000]
    kl = [f"top {k}" for k in Ks]

    # Figure 1: the signal
    sig = D["signal"]
    fig1 = figure(1, grouped_bars("Share of pages whose gap was still there in 16–31 March",
                                  [s["bucket"] for s in sig], [("gap persists", "--s1", [s["rate"] for s in sig])],
                                  "pct", ymax=1.0),
                  f"Pages grouped by how their CTR in 1–15 March compared with their position tier's peers "
                  f"(1.0 = same as peers). The further below peers a page starts, the more often it stays below half "
                  f"of peers two weeks later. All gradable pages, n = {sum(s['n'] for s in sig):,}; base rate {fmt(D['signal_base_rate'], 'pct')}.",
                  table(["CTR vs peers, 1–15 March", "pages", "gap still there"],
                        [[s["bucket"], f"{s['n']:,}", fmt(s["rate"], "pct")] for s in sig]))

    # Figure 2 + 3: model vs baseline
    def series(block, key):
        return [("baseline rule", "--s2", [block["baseline"][f"{key}@{k}"] for k in Ks]),
                ("model", "--s1", [block["model"][f"{key}@{k}"] for k in Ks])]

    def comp_rows(block, key, kind):
        return [[f"top {k}", fmt(block["baseline"][f"{key}@{k}"], kind), fmt(block["model"][f"{key}@{k}"], kind)] for k in Ks]

    fig2 = figure(2,
                  grouped_bars("March 2026 · clients the model never saw", kl, series(mar, "precision"), "pct", ymax=1.0) +
                  grouped_bars("June 2026 · sealed test, one quarter later", kl, series(jun, "precision"), "pct", ymax=1.0),
                  "Precision@K: the share of the top K pages whose CTR was still under half of peers in the second half "
                  "of the month. March panel: out-of-fold scores, grouped by client. June panel: the model trained on March, applied once "
                  f"to June. Base rate for any page in reach: {fmt(mar['base_rate_in_reach'], 'pct')} (March), "
                  f"{fmt(jun['base_rate_in_reach'], 'pct')} (June).",
                  table(["", "baseline (March)", "model (March)"], comp_rows(mar, "precision", "pct")) +
                  table(["", "baseline (June)", "model (June)"], comp_rows(jun, "precision", "pct")))
    fig3 = figure(3,
                  grouped_bars("March 2026 · clients the model never saw", kl, series(mar, "missed_clicks_h2"), "int") +
                  grouped_bars("June 2026 · sealed test", kl, series(jun, "missed_clicks_h2"), "int"),
                  "Clicks the top K pages still missed in the second half of the month, against what their peers' CTR would "
                  "have brought. This is the size of what the list points at. Higher is better.",
                  table(["", "baseline (March)", "model (March)"], comp_rows(mar, "missed_clicks_h2", "int")) +
                  table(["", "baseline (June)", "model (June)"], comp_rows(jun, "missed_clicks_h2", "int")))

    imp = D["importance"][:8]
    fig4 = figure(4, hbars("Drop in held-out AUC when one feature is shuffled", [i["feature"] for i in imp],
                           [i["auc_drop"] for i in imp], "num"),
                  "Permutation importance, averaged over the five client folds. Last month's CTR gap carries the most "
                  "weight. No single feature dominates the way a leaked column would.")

    conf = D["playbook"]["confidence_lookback"]
    fig5 = figure(5, grouped_bars("Share of June list pages whose gap was still there in 16–30 June",
                                  [c["confidence"] for c in conf], [("gap persists", "--s1", [c["gap_still_there"] for c in conf])],
                                  "pct", ymax=1.0),
                  "Looking back after the outcome: the model's confidence tag sorts the list. The tag was set on 15 June, "
                  "before any of this was known.",
                  table(["confidence", "pages", "gap still there"],
                        [[c["confidence"], f"{c['pages']:,}", fmt(c["gap_still_there"], "pct")] for c in conf]))

    pb = D["playbook"]
    top = pb["top20"]
    top_rows = [[str(r["rank"]), escape(r["client"]), escape(r["tier_h1"]), f"{r['pos_h1']:.1f}", f"{r['impr_h1']:,.0f}",
                 f"{r['ctr_h1']:.3f}%", f"{r['peer_ctr_h1']:.3f}%", f"{r['missed_clicks_h1']:,.0f}", escape(r["confidence"]),
                 f"<code>{escape(r['action'])}</code>",
                 "<br>".join(f"<code>{escape(c)}</code>" for c in r["reason_codes"].split(";") if c != "CTR_UNDER_HALF_OF_PEERS") or "—"]
                for r in top[:12]]
    actions = pb["actions"]

    nbs = {k: NB + v for k, v in {
        "ml07": "w04_baseline_score.ipynb", "ml08": "w05_model.ipynb", "ml09": "w06_validation_audit.ipynb",
        "ml10": "w07_action_playbook.ipynb", "cap": "capstone.ipynb", "ml04": "w03_data_contract.ipynb"}.items()}

    html = TEMPLATE
    repl = {
        "{{FIG1}}": fig1, "{{FIG2}}": fig2, "{{FIG3}}": fig3, "{{FIG4}}": fig4, "{{FIG5}}": fig5,
        "{{TOP}}": table(["rank", "client", "tier", "position", "impressions", "CTR", "peer CTR", "missed clicks",
                          "confidence", "action", "extra reason codes"], top_rows, "small"),
        "{{A_REWRITE}}": f"{actions['REWRITE_TITLE_AND_META']:,}",
        "{{A_STRIKE}}": f"{actions['REWRITE_TITLE_META_AND_REVIEW_RANKING']:,}",
        "{{A_CHECK}}": f"{actions['CHECK_TRACKING_FIRST']:,}",
        "{{A_MONITOR}}": f"{actions['MONITOR']:,}",
        "{{Q_PAGES}}": f"{pb['queue_pages']:,}", "{{Q_CLIENTS}}": str(pb["queue_clients"]),
        "{{Q_MISSED}}": f"{pb['missed_clicks']:,}",
        "{{REPO}}": REPO,
    }
    for k, v in nbs.items():
        repl["{{NB_" + k.upper() + "}}"] = v
    for k, v in repl.items():
        html = html.replace(k, v)
    assert "{{" not in html, "unfilled placeholder"
    Path(out_path).write_text(html, encoding="utf-8")
    Path(out_path).with_name(".nojekyll").write_text("", encoding="utf-8")
    return html


TEMPLATE = (Path(__file__).with_name("paper_template.html")).read_text(encoding="utf-8")

if __name__ == "__main__":
    build()
    print("wrote docs/index.html")
