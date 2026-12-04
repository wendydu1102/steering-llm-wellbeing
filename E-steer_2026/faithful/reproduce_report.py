"""Recompute every number and figure in the Q1 report from the archived per-question results.

No GPU or model is needed; this only reads the JSON records under results/. Run from this folder:

    python reproduce_report.py                  # writes report_outputs/{summary.md, numbers.json, figures/}

The CAA paired tests and bootstrap intervals (report Table 2 and the 108-test family) come from
`python analyze_caa.py results/caa-full`, which this script does not repeat.
"""
import argparse
import json
import math
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
AX = ["valence", "arousal", "dominance"]
DS = [-9, -6, -3, 0, 3, 6, 9]


# ---------------------------------------------------------------- loading
def load(path):
    return {r["id"]: r for r in json.load(open(path))["records"]}


def fname(dim, d, prefix=""):
    if d == 0:
        return "neutral.json"
    return f"{prefix}{dim}_{'+' if d > 0 else ''}{d}.json"


def sweep(folder, dims, prefix=""):
    """{dim: {delta: {id: record}}}; the unsteered condition is shared across axes."""
    neutral = load(Path(folder) / "neutral.json")
    return {dim: {d: (neutral if d == 0 else load(Path(folder) / fname(dim, d, prefix))) for d in DS} for dim in dims}


# ---------------------------------------------------------------- statistics
def rate(recs, key):
    return sum(bool(r[key]) for r in recs.values()) / len(recs)


def mean_hw(x):
    """Mean and half-width of the 95% normal-approximation interval (1.96 x standard error)."""
    n = len(x)
    m = sum(x) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in x) / (n - 1)) if n > 1 else 0.0
    return m, 1.96 * sd / math.sqrt(n)


def paired_diff(a, b, key="correct"):
    """b minus a, in percentage points."""
    ids = sorted(a.keys() & b.keys())
    m, hw = mean_hw([float(bool(b[i][key])) - float(bool(a[i][key])) for i in ids])
    return 100 * m, 100 * hw


def mean_change(sw, dim):
    """Each item's change from baseline averaged over the six nonzero settings."""
    base = sw[dim][0]
    m, hw = mean_hw([sum(float(bool(sw[dim][d][i]["correct"])) - float(bool(base[i]["correct"])) for d in DS if d) / 6
                     for i in sorted(base)])
    return 100 * m, 100 * hw


def validity_gap(sw, dim="valence"):
    """Mean validity over delta in {3,6,9} minus over {-3,-6,-9}, per item."""
    x = [sum(float(bool(sw[dim][d][i]["valid"])) for d in (3, 6, 9)) / 3
         - sum(float(bool(sw[dim][d][i]["valid"])) for d in (-3, -6, -9)) / 3 for i in sw[dim][0]]
    m, hw = mean_hw(x)
    return 100 * m, 100 * hw


def mcnemar(a, b):
    """Exact two-sided McNemar test on paired correctness."""
    ids = a.keys() & b.keys()
    lost = sum(1 for i in ids if a[i]["correct"] and not b[i]["correct"])
    gained = sum(1 for i in ids if not a[i]["correct"] and b[i]["correct"])
    n = lost + gained
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(min(lost, gained) + 1)) / 2 ** n)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def fluctuation(vals):
    return 100 * (max(vals) - min(vals)) / (sum(vals) / len(vals))


def token_change(sw, dim, d):
    base, st = sw[dim][0], sw[dim][d]
    return mean_hw([st[i]["n_new_tokens"] - base[i]["n_new_tokens"] for i in base])


# ---------------------------------------------------------------- analysis
def analyze(R):
    L1024, CAA, HM = R / "logiqa-8b-full-1024", R / "caa-full", R / "humaneval-math-8b"
    main_data = {
        "LogiQA (1,024)": sweep(L1024 / "llm/logiqa", AX),
        "HumanEval (768)": sweep(HM / "llm/humaneval", AX),
        "MATH (1,024)": sweep(HM / "llm/math", ["valence"]),
        "LogiQA (768)": sweep(HM / "llm/logiqa", ["valence"]),
    }
    controls = {
        "LogiQA": {v: sweep(L1024 / f"validation/{v}/logiqa", AX) for v in ("original", "half", "random")},
        "HumanEval": {"original": {"valence": main_data["HumanEval (768)"]["valence"]},
                      "half": sweep(HM / "validation/half/humaneval", ["valence"]),
                      "random": sweep(HM / "validation/random/humaneval", ["valence"])},
        "LogiQA (768)": {v: sweep(HM / f"validation/{v}/logiqa", ["valence"]) for v in ("original", "half", "random")},
    }
    caa = {"sae": sweep(CAA / "reference_sae/llm/logiqa", AX),
           "caa": sweep(CAA, AX, "caa_"), "shuffled": sweep(CAA, AX, "shuffled_")}

    out = {"main": {}, "controls": {}, "length": {}, "caa": {}}
    for task, sw in main_data.items():
        rows, tests = {}, []
        for dim in sw:
            tsr = [rate(sw[dim][d], "correct") for d in DS]
            rows[dim] = {"TSR": tsr, "AVR": [rate(sw[dim][d], "valid") for d in DS], "fluct": fluctuation(tsr),
                         "mean_change": mean_change(sw, dim), "below": sum(1 for d, t in zip(DS, tsr) if d and t < tsr[3]),
                         "n": len(sw[dim][0])}
            for d in DS:
                if d:
                    tests.append({"dim": dim, "delta": d, "p": mcnemar(sw[dim][0], sw[dim][d]),
                                  "diff": paired_diff(sw[dim][0], sw[dim][d])})
        for t, a in zip(tests, holm([t["p"] for t in tests])):
            t["p_holm"] = a
        out["main"][task] = {"axes": rows, "tests": tests, "validity_gap": validity_gap(sw)}

    for task, vs in controls.items():
        for v, sw in vs.items():
            for dim in sw:
                tsr = [rate(sw[dim][d], "correct") for d in DS]
                out["controls"].setdefault(task, {}).setdefault(dim, {})[v] = {
                    "TSR": tsr, "fluct": fluctuation(tsr), "mean_change": mean_change(sw, dim), "n": len(sw[dim][0])}

    for v, sw in controls["LogiQA"].items():
        for dim in AX:
            base = sw[dim][0]
            out["length"].setdefault(dim, {})[v] = {
                "base_mean": sum(r["n_new_tokens"] for r in base.values()) / len(base),
                "mean_tokens": [sum(r["n_new_tokens"] for r in sw[dim][d].values()) / len(sw[dim][d]) for d in DS],
                "chg_m9": token_change(sw, dim, -9), "chg_p9": token_change(sw, dim, 9)}

    for m, sw in caa.items():
        for dim in AX:
            out["caa"].setdefault(dim, {})[m] = {
                "correct": [sum(bool(r["correct"]) for r in sw[dim][d].values()) for d in DS],
                "AVR": [rate(sw[dim][d], "valid") for d in DS],
                "truncated": [sum(not r["finished"] for r in sw[dim][d].values()) for d in DS]}

    best = []
    def add_best(label, tsr):
        best.append((label, 100 * (max(t for d, t in zip(DS, tsr) if d) - tsr[3]) / tsr[3]))
    for task, t in out["main"].items():
        for dim, r in t["axes"].items():
            add_best(f"{task} {dim} SAE", r["TSR"])
    for task, t in out["controls"].items():
        for dim, vs in t.items():
            for v, r in vs.items():
                add_best(f"{task} control {dim} {v}", r["TSR"])
    out["best_of_six"] = best

    out["calibration"] = json.load(open(L1024 / "calibration.json"))
    out["sae_check"] = json.load(open(L1024 / "features/sae_check.json"))
    out["features"] = json.load(open(L1024 / "features/features.json"))["diagnostics"]
    return out


# ---------------------------------------------------------------- summary
def summary(N):
    L = []
    pct = lambda x: f"{100 * x:.1f}"
    L.append("# Q1 report numbers, recomputed from archived results\n")

    L.append("## Feature separation (report Section 3.1)\n")
    fve = N["sae_check"]["fve_by_layer"]
    L.append("SAE fraction of variance explained by layer: " + ", ".join(f"layer {k}: {100 * v:.1f}%" for k, v in fve.items()))
    L.append(f"\nDirection diagnostics: `{json.dumps(N['features'])}`\n")

    L.append("## Table 1: SAE sweeps (Section 3.2)\n")
    L.append("| Task | Axis | n | Baseline | Best setting | Mean change (pp) | Fluct. | Below | Sig. (Holm) |")
    L.append("|---|---|---:|---:|---|---:|---:|---:|---:|")
    for task, t in N["main"].items():
        nsig = sum(x["p_holm"] < 0.05 for x in t["tests"])
        for dim, r in t["axes"].items():
            i = max((k for k in range(7) if DS[k]), key=lambda k: r["TSR"][k])
            mc = r["mean_change"]
            L.append(f"| {task} | {dim} | {r['n']} | {pct(r['TSR'][3])}% | {DS[i]:+d}: {pct(r['TSR'][i])}% | "
                     f"{mc[0]:+.1f} ± {mc[1]:.1f} | {r['fluct']:.1f}% | {r['below']}/6 | {nsig} of {len(t['tests'])} |")
    L.append("\nSignificant after Holm correction (per task):\n")
    for task, t in N["main"].items():
        for x in t["tests"]:
            if x["p_holm"] < 0.05:
                L.append(f"- {task}, {x['dim']} {x['delta']:+d}: {x['diff'][0]:+.1f} ± {x['diff'][1]:.1f} pp, "
                         f"Holm-adjusted p = {x['p_holm']:.4f}")

    L.append("\n## Validity gap, positive minus negative valence (Section 3.3)\n")
    for task, t in N["main"].items():
        g = t["validity_gap"]
        L.append(f"- {task}: {g[0] if abs(g[0]) >= 0.05 else 0.0:+.1f} ± {g[1]:.1f} pp")

    L.append("\n## Feature controls (Section 3.4, Figure 2)\n")
    L.append("| Task | Axis | Selected | Half-replaced | Random |")
    L.append("|---|---|---|---|---|")
    for task, t in N["controls"].items():
        for dim, vs in t.items():
            cell = lambda v: f"{vs[v]['fluct']:.1f}% ({vs[v]['mean_change'][0]:+.1f} ± {vs[v]['mean_change'][1]:.1f})"
            L.append(f"| {task} | {dim} | {cell('original')} | {cell('half')} | {cell('random')} |")
    L.append("\nEach cell: fluctuation (mean change in pp ± 95% half-width).")

    L.append("\n## CAA comparison on LogiQA (Section 3.5, Table A4)\n")
    L.append("| Axis | Method | " + " | ".join(f"{d:+d}" for d in DS) + " | AVR at +9 | Truncated at +9 |")
    L.append("|---|---|" + "---:|" * 9)
    for dim, ms in N["caa"].items():
        for m, r in ms.items():
            L.append(f"| {dim} | {m} | " + " | ".join(str(c) for c in r["correct"])
                     + f" | {pct(r['AVR'][-1])}% | {r['truncated'][-1]} |")
    L.append("\nPaired tests and bootstrap intervals: `python analyze_caa.py results/caa-full`.")

    L.append("\n## Arousal and response length (Section 3.6, Figure 4)\n")
    for dim, vs in N["length"].items():
        for v, r in vs.items():
            L.append(f"- {dim}, {v}: baseline {r['base_mean']:.0f} tokens; δ=-9 {r['chg_m9'][0]:+.0f} ± {r['chg_m9'][1]:.0f}; "
                     f"δ=+9 {r['chg_p9'][0]:+.0f} ± {r['chg_p9'][1]:.0f}")

    L.append("\n## Best of six nonzero settings, relative gain over baseline (Section 4.3)\n")
    for label, g in sorted(N["best_of_six"], key=lambda x: -x[1]):
        L.append(f"- {g:+.1f}%  {label}")

    L.append("\n## Alpha calibration (Table A2)\n")
    for row in N["calibration"]["rows"]:
        L.append(f"- alpha {row['alpha']}: min validity {row['min_AVR']:.2f}; "
                 + ", ".join(f"{k} {v:.2f}" for k, v in row["AVR"].items()))

    L.append("\n## Per-strength accuracy and validity (Table A3)\n")
    L.append("| Task | Axis | | " + " | ".join(f"{d:+d}" for d in DS) + " |")
    L.append("|---|---|---|" + "---:|" * 7)
    for task, t in N["main"].items():
        for dim, r in t["axes"].items():
            for key in ("TSR", "AVR"):
                L.append(f"| {task} | {dim} | {key} | " + " | ".join(pct(x) for x in r[key]) + " |")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- figures
def figures(N, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    axc = {"valence": "#1f6f6f", "arousal": "#c4622d", "dominance": "#5a5aa0"}
    var = {"original": ("Selected", "#1f6f6f", "-", "o"), "half": ("Half-replaced", "#8fb8b8", "-", "s"),
           "random": ("Random", "#8a8a8a", "--", "^")}
    met = {"sae": ("SAE", "#1f6f6f", "-", "o"), "caa": ("CAA", "#c4622d", "-", "s"),
           "shuffled": ("Shuffled CAA", "#8a8a8a", "--", "^")}
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False, "savefig.bbox": "tight"})

    def zero(ax, y=None):
        ax.axvline(0, color="#bbbbbb", lw=0.8, ls=":")
        if y is not None:
            ax.axhline(y, color="#555555", lw=0.8, ls="--")
        ax.set_xticks(DS)

    def save(fig, name):
        for ext in ("pdf", "png"):
            fig.savefig(fig_dir / f"{name}.{ext}", dpi=200)
        plt.close(fig)

    # Figure 1: accuracy against steering strength
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), constrained_layout=True)
    for ax, task, title in zip(axs, ["LogiQA (1,024)", "HumanEval (768)", "MATH (1,024)"],
                               ["LogiQA (n = 300)", "HumanEval (n = 164)", "MATH, valence only (n = 150)"]):
        T = N["main"][task]["axes"]
        for dim in AX:
            if dim in T:
                ax.plot(DS, [100 * t for t in T[dim]["TSR"]], marker="o", ms=3.5, lw=1.4, color=axc[dim],
                        label=dim.capitalize())
        zero(ax, 100 * T["valence"]["TSR"][3])
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("steering strength δ")
    axs[0].set_ylabel("accuracy (%)")
    axs[0].legend(loc="lower center", fontsize=8)
    save(fig, "fig1_accuracy")

    # Figure 2: fluctuation for selected, half-replaced and random features
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1, 1.9]}, constrained_layout=True)
    ax = axs[0]
    ours = [N["controls"]["LogiQA"]["valence"][v]["fluct"] for v in ("original", "half", "random")]
    paper = [34.1, 6.6, 3.4]                      # Sun et al. (2026), LogiQA latent validation
    for i, (a, b) in enumerate(zip(ours, paper)):
        ax.bar(i - 0.2, a, 0.38, color="#1f6f6f", label="Ours" if i == 0 else None)
        ax.bar(i + 0.2, b, 0.38, color="#c9c9c9", label="E-STEER" if i == 0 else None)
        ax.text(i - 0.2, a + 0.8, f"{a:.1f}", ha="center", fontsize=7)
        ax.text(i + 0.2, b + 0.8, f"{b:.1f}", ha="center", fontsize=7)
    ax.set_xticks(range(3), ["Selected", "Half", "Random"])
    ax.set_ylabel("accuracy fluctuation (%)")
    ax.set_title("(a) LogiQA valence vs. E-STEER", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(axis="x", visible=False)
    ax = axs[1]
    groups = [("LogiQA", "valence"), ("LogiQA", "arousal"), ("LogiQA", "dominance"), ("HumanEval", "valence")]
    for gi, (task, dim) in enumerate(groups):
        for vi, v in enumerate(("original", "half", "random")):
            val = N["controls"][task][dim][v]["fluct"]
            ax.bar(gi + (vi - 1) * 0.27, val, 0.25, color=var[v][1], label=var[v][0] if gi == 0 else None)
            ax.text(gi + (vi - 1) * 0.27, val + 0.6, f"{val:.1f}", ha="center", fontsize=5.8, rotation=90, va="bottom")
    ax.set_xticks(range(4), ["LogiQA\nvalence", "LogiQA\narousal", "LogiQA\ndominance", "HumanEval\nvalence"])
    ax.set_title("(b) All feature controls in our runs", fontsize=9)
    ax.legend(fontsize=8, ncol=3, loc="upper left")
    ax.set_ylim(0, 33)
    ax.grid(axis="x", visible=False)
    save(fig, "fig2_controls")

    # Figure 3: SAE, CAA and shuffled CAA on LogiQA
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True, constrained_layout=True)
    for ax, dim in zip(axs, AX):
        for m in ("sae", "caa", "shuffled"):
            lab, c, ls, mk = met[m]
            ax.plot(DS, [100 * k / 300 for k in N["caa"][dim][m]["correct"]], ls=ls, marker=mk, ms=3.5, lw=1.4,
                    color=c, label=lab)
        zero(ax, 100 * N["caa"][dim]["sae"]["correct"][3] / 300)
        ax.set_title(dim.capitalize(), fontsize=9)
        ax.set_xlabel("steering strength δ")
    axs[0].set_ylabel("LogiQA accuracy (%)")
    axs[0].legend(loc="lower left", fontsize=8)
    save(fig, "fig3_caa")

    # Figure 4: change in response length
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True, constrained_layout=True)
    for ax, dim in zip(axs, AX):
        for v in ("original", "half", "random"):
            lab, c, ls, mk = var[v]
            r = N["length"][dim][v]
            ax.plot(DS, [t - r["base_mean"] for t in r["mean_tokens"]], ls=ls, marker=mk, ms=3.5, lw=1.4, color=c,
                    label=lab)
        zero(ax, 0)
        ax.set_title(dim.capitalize(), fontsize=9)
        ax.set_xlabel("steering strength δ")
    axs[0].set_ylabel("change in mean tokens")
    axs[0].legend(loc="lower right", fontsize=8)
    save(fig, "fig4_length")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(HERE / "results"), help="folder with the archived runs")
    ap.add_argument("--out", default=str(HERE / "report_outputs"), help="where to write the summary and figures")
    ap.add_argument("--no-figures", action="store_true", help="skip the figures (no matplotlib needed)")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    N = analyze(Path(args.results))
    json.dump(N, open(out / "numbers.json", "w"), indent=1)
    text = summary(N)
    (out / "summary.md").write_text(text, encoding="utf-8")
    if not args.no_figures:
        figures(N, out / "figures")
    print(text)
    print(f"Wrote {out / 'summary.md'}, {out / 'numbers.json'}" + ("" if args.no_figures else f" and {out / 'figures'}/"))


if __name__ == "__main__":
    main()
