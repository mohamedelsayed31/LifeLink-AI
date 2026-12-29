"""LifeLink experiment - analysis (item 11: results using ANOVA).

Usage (cmd, inside the kit folder):   python analyze.py
Reads data/experiment_data.csv (+ data/ratings.csv) and writes to results/:
  Results_Report.html  - printable report (open in a browser -> Ctrl+P -> Save as PDF)
  Results_Report.md    - same text for copying into the report
  chart_*.png          - figures
  summary_per_user.csv - per participant x condition values used in the ANOVA
Every number comes from the CSV files. Nothing is typed by hand.
"""
import base64, io, os, sys
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.anova import AnovaRM
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "experiment_data.csv")
RATE = os.path.join(HERE, "data", "ratings.csv")
OUT = os.path.join(HERE, "results")
ALPHA = 0.05
LABEL = config.CONDITION_LABELS

def fmt_p(p):
    return "p < .001" if p < 0.001 else f"p = {p:.3f}".replace("0.", ".", 1)

def analyse(wide_long, dv, name, unit):
    """wide_long: rows user_id, condition, dv (one value per user x condition)."""
    d = wide_long.dropna(subset=[dv])
    users = d.groupby("user_id")["condition"].nunique()
    complete = users[users == d["condition"].nunique()].index
    d = d[d.user_id.isin(complete)]
    k, n = d["condition"].nunique(), d["user_id"].nunique()
    res = {"name": name, "unit": unit, "n": n, "k": k, "dv": dv}
    desc = d.groupby("condition")[dv].agg(["mean", "std"]).reindex([c for c in config.CONDITIONS if c in d.condition.unique()])
    res["desc"] = desc
    if n < 2 or k < 2:
        res["text"] = f"{name}: not enough complete data (n = {n} participants with all conditions)."
        return res
    if d[dv].round(9).nunique() == 1:
        res["text"] = (f"{name}: every participant had the same value ({d[dv].iloc[0]:.2f} {unit}) "
                       "in every condition, so no test is possible (no variance).")
        return res
    a = AnovaRM(d, depvar=dv, subject="user_id", within=["condition"]).fit().anova_table
    F, df1, df2, p = (float(a["F Value"].iloc[0]), int(a["Num DF"].iloc[0]),
                      int(a["Den DF"].iloc[0]), float(a["Pr > F"].iloc[0]))
    eta = F * df1 / (F * df1 + df2) if np.isfinite(F) else float("nan")
    piv = d.pivot(index="user_id", columns="condition", values=dv)[list(desc.index)]
    if k == 2:
        try:
            w = stats.wilcoxon(piv.iloc[:, 0], piv.iloc[:, 1])
            np_txt = f"Wilcoxon signed-rank W = {w.statistic:.1f}, {fmt_p(w.pvalue)}"
        except ValueError:
            np_txt = "Wilcoxon test not computable (all differences zero)"
    else:
        f = stats.friedmanchisquare(*[piv[c] for c in piv.columns])
        np_txt = f"Friedman chi2({k-1}) = {f.statistic:.2f}, {fmt_p(f.pvalue)}"
    res.update(F=F, df1=df1, df2=df2, p=p, eta=eta, np_txt=np_txt)
    best = desc["mean"].idxmin() if dv in ("time_s", "errors_per_trial") else desc["mean"].idxmax()
    means = "; ".join(f"{LABEL.get(c, c)}: M = {r['mean']:.2f} {unit}, SD = {r['std']:.2f}" for c, r in desc.iterrows())
    sig = p < ALPHA
    res["text"] = (
        f"A one-way repeated-measures ANOVA showed {'a statistically significant' if sig else 'no statistically significant'} "
        f"effect of input technique on {name.lower()}, F({df1}, {df2}) = {F:.2f}, {fmt_p(p)}, partial eta^2 = {eta:.2f} "
        f"(n = {n}). Means: {means}. "
        + (f"{LABEL.get(best, best)} performed best on this measure. " if sig else
           "The observed difference may be due to chance given the small sample. ")
        + f"Non-parametric check: {np_txt}."
    )
    res["sig"] = sig
    return res

def chart(d, dv, title, ylab, path):
    conds = [c for c in config.CONDITIONS if c in d.condition.unique()]
    fig, ax = plt.subplots(figsize=(5, 3.6), dpi=150)
    m = d.groupby("condition")[dv].mean().reindex(conds)
    s = d.groupby("condition")[dv].std().reindex(conds)
    x = np.arange(len(conds))
    ax.bar(x, m.values, yerr=s.values, capsize=5, color="#4C78A8", alpha=0.85, width=0.55)
    for u, g in d.groupby("user_id"):
        g = g.set_index("condition").reindex(conds)
        ax.plot(x, g[dv].values, color="#555", alpha=0.45, marker="o", ms=3, lw=1)
    ax.set_xticks(x, [LABEL.get(c, c).split(" (")[0] for c in conds])
    ax.set_ylabel(ylab); ax.set_title(title, fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.01, "Bars: mean ± SD · lines: individual participants", fontsize=7, color="#666")
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(path); plt.close(fig)

def main():
    if not os.path.exists(DATA):
        sys.exit("No data yet: run run_session.py first (data/experiment_data.csv not found).")
    os.makedirs(OUT, exist_ok=True)
    t = pd.read_csv(DATA)
    agg = t.groupby(["user_id", "condition"]).agg(
        time_s=("time_s", "mean"), success_rate=("success", lambda s: 100 * s.mean()),
        errors_per_trial=("error_count", "mean"), trials=("task", "size")).reset_index()
    if os.path.exists(RATE):
        r = pd.read_csv(RATE)
        keys = [k for k, _ in config.RATINGS]
        r["rating"] = r[keys].mean(axis=1)
        agg = agg.merge(r[["user_id", "condition", "rating"]], on=["user_id", "condition"], how="left")
    agg.to_csv(os.path.join(OUT, "summary_per_user.csv"), index=False)

    measures = [("time_s", "Task completion time", "s", "Mean time per request (s)"),
                ("errors_per_trial", "Errors per trial", "errors", "Errors per trial"),
                ("success_rate", "Success rate", "%", "Requests sent correctly (%)")]
    if "rating" in agg:
        measures.append(("rating", "Subjective rating", "/5", "Mean rating (1-5)"))
    results, charts = [], []
    for dv, name, unit, ylab in measures:
        res = analyse(agg[["user_id", "condition", dv]], dv, name, unit)
        results.append(res)
        p = os.path.join(OUT, f"chart_{dv}.png")
        chart(agg, dv, name, ylab, p); charts.append((name, p))

    n_users = t.user_id.nunique()
    conds = [c for c in config.CONDITIONS if c in t.condition.unique()]
    method = (
        f"**Participants and design.** {n_users} participants completed a within-subjects experiment with "
        f"{len(conds)} input techniques ({', '.join(LABEL.get(c, c) for c in conds)}). The order of techniques "
        f"was counterbalanced across participants. In each technique, participants sent {len(config.TASKS)} "
        f"requests ({', '.join(config.TASKS)}), each {config.REPETITIONS} times, in a randomized order "
        f"({len(t)} trials in total).\n\n"
        "**Measures.** Task completion time (from the end of the instruction until the request appeared on the "
        "nurse screen), errors (wrong selections, Back actions, false triggers), success (correct request "
        "received) and, after each technique, three 5-point ratings (ease, comfort, confidence).\n\n"
        f"**Analysis.** Trials were averaged per participant and technique. Each measure was analysed with a "
        f"one-way repeated-measures ANOVA (alpha = {ALPHA}), with partial eta^2 as effect size. Because the "
        "sample is small, a non-parametric test (" + ("Wilcoxon signed-rank" if len(conds) == 2 else "Friedman") +
        ") was run as a robustness check."
    )
    hyp = ("**Hypotheses.** H1: task completion time differs between input techniques. "
           "H2: the number of errors differs between input techniques. "
           "H3: subjective ratings differ between input techniques. "
           "(H0 for each: no difference.)")

    def table(res):
        rows = "".join(f"<tr><td>{LABEL.get(c, c)}</td><td>{r['mean']:.2f}</td><td>{r['std']:.2f}</td></tr>"
                       for c, r in res["desc"].iterrows())
        stat = (f"F({res['df1']}, {res['df2']}) = {res['F']:.2f}, {fmt_p(res['p'])}, partial η² = {res['eta']:.2f}"
                if "F" in res else "–")
        return (f"<h3>{res['name']} ({res['unit']})</h3><table><tr><th>Technique</th><th>Mean</th><th>SD</th></tr>"
                f"{rows}</table><p class=s>{stat}</p><p>{res['text']}</p>")

    md = ["# LifeLink AAC – Experiment results (ANOVA)", "", hyp, "", method, "", "## Results", ""]
    for res in results:
        md += [f"### {res['name']}", "", "| Technique | Mean | SD |", "|---|---|---|"]
        md += [f"| {LABEL.get(c, c)} | {r['mean']:.2f} | {r['std']:.2f} |" for c, r in res["desc"].iterrows()]
        md += ["", res["text"], "", f"![{res['name']}](chart_{res['dv']}.png)", ""]
    md += ["## Limitations", "",
           f"The sample (n = {n_users}) is small and participants were team contacts rather than patients, so the "
           "results show feasibility, not clinical effectiveness. Sessions were run on one laptop under similar lighting."]
    open(os.path.join(OUT, "Results_Report.md"), "w", encoding="utf-8").write("\n".join(md))

    def img(p):
        return "data:image/png;base64," + base64.b64encode(open(p, "rb").read()).decode()
    import markdown_free as mf  # local tiny helper below
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>LifeLink experiment results</title>
<style>body{{font-family:Arial,sans-serif;max-width:820px;margin:30px auto;line-height:1.45;color:#222}}
table{{border-collapse:collapse;margin:6px 0}}td,th{{border:1px solid #bbb;padding:4px 10px}}th{{background:#eef}}
.s{{font-weight:bold}}img{{max-width:420px;display:block;margin:8px 0 18px}}</style></head><body>
<h1>LifeLink AAC – Experiment results (ANOVA)</h1>{mf.p(hyp)}{mf.p(method)}<h2>Results</h2>
{''.join(table(r) + f'<img src="{img(c[1])}">' for r, c in zip(results, charts))}
<h2>Limitations</h2><p>The sample (n = {n_users}) is small and participants were team contacts rather than patients, so the results show feasibility, not clinical effectiveness.</p>
</body></html>"""
    open(os.path.join(OUT, "Results_Report.html"), "w", encoding="utf-8").write(html)
    print("\n".join(r["text"] for r in results))
    print(f"\nWritten to {OUT}: Results_Report.html, Results_Report.md, charts, summary_per_user.csv")

if __name__ == "__main__":
    main()
