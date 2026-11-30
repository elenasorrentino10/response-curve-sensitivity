"""Run the whole experiment and write docs/ (charts, results.md, results.json).

    python experiment.py            # full run (bootstrap with 50 resamples)
    python experiment.py --quick    # fewer resamples and budgets, used in CI

Steps:
1. synthetic weekly data for 4 channels (seed 42, true response = NBD reach);
2. fit Hill, log and exponential curves to each channel;
3. for each curve choice, find the budget split that maximises combined reach;
4. compare the plans: shares, loss ("regret") against the other curves and the truth;
5. robust plan (minimax regret over the three curves);
6. budget sweep, from inside to well outside the observed spend range;
7. bootstrap: resample the weeks, refit, replan, see how much the shares move.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import curves
import optimizer as op
import synth

DOCS = Path(__file__).parent / "docs"
BUDGETS_REF = (300_000, 1_200_000)  # inside / outside the observed range (sum of maxima = 400k)

# colours: reference categorical palette (light), truth in neutral ink
COL = {"hill": "#2a78d6", "log": "#eb6834", "exp": "#1baf7a", "truth": "#52514e", "robust": "#6250d6"}
CH_COL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def truth_responses():
    return [lambda x, ch=ch: synth.true_reach(ch, x) for ch in synth.CHANNELS]


def plan_set(fits, budget, n_starts=12):
    names = [c.name for c in synth.CHANNELS]
    worlds = {c: [fits[n][c] for n in names] for c in curves.CURVES}
    plans = {c: op.optimise(worlds[c], budget, n_starts) for c in curves.CURVES}
    plans["robust"] = op.optimise_minimax_regret(list(worlds.values()), budget, n_starts)
    plans["equal split"] = np.full(len(names), budget / len(names))
    worlds["truth"] = truth_responses()
    plans["truth (oracle)"] = op.optimise(worlds["truth"], budget, n_starts)
    return plans, worlds


def regret_matrix(plans, worlds, budget, n_starts=12):
    best = {w: op.combined(f, op.optimise(f, budget, n_starts)) for w, f in worlds.items()}
    return {p: {w: 100 * (best[w] - op.combined(f, x)) for w, f in worlds.items()} for p, x in plans.items()}


def bootstrap(data, budget, n_boot, seed=7):
    rng = np.random.default_rng(seed)
    names = [c.name for c in synth.CHANNELS]
    out = {c: [] for c in curves.CURVES}
    for _ in range(n_boot):
        fits = {}
        for n in names:
            x, y = data[n]
            i = rng.integers(0, len(x), len(x))
            fits[n] = curves.fit_all(x[i], y[i])
        for c in curves.CURVES:
            out[c].append(op.optimise([fits[n][c] for n in names], budget, n_starts=6) / budget)
    return {c: np.array(v) for c, v in out.items()}


# ----------------------------------------------------------------------------- charts

def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def chart_curves(data, fits, path):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for ax, ch in zip(axes.flat, synth.CHANNELS):
        x, y = data[ch.name]
        grid = np.linspace(0, ch.spend_hi * 6, 300)
        ax.axvspan(ch.spend_lo / 1e3, ch.spend_hi / 1e3, color=GRID, alpha=0.6, lw=0)
        ax.scatter(x / 1e3, y * 100, s=9, color=MUTED, alpha=0.45, lw=0)
        ax.plot(grid / 1e3, synth.true_reach(ch, grid) * 100, color=COL["truth"], lw=2, ls="--", label="truth (NBD)")
        for c in curves.CURVES:
            f = fits[ch.name][c]
            ax.plot(grid / 1e3, np.clip(f(grid), 0, 1) * 100, color=COL[c], lw=2, label=f"{c} (R² {f.r2:.3f})")
        ax.set_title(ch.name, loc="left", fontsize=10, color=INK)
        ax.set_xlabel("weekly spend (k€)", fontsize=8, color=MUTED)
        ax.set_ylabel("reach (% of universe)", fontsize=8, color=MUTED)
        _style(ax)
        ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.suptitle("Same data, same fit quality, different curves outside the observed range (grey band)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def chart_allocation(all_plans, path):
    names = [c.name for c in synth.CHANNELS]
    fig, axes = plt.subplots(1, len(all_plans), figsize=(11, 3.6), constrained_layout=True, sharey=True)
    for ax, (budget, plans) in zip(np.atleast_1d(axes), all_plans.items()):
        labels = list(plans)
        for row, p in enumerate(labels):
            left = 0.0
            shares = plans[p] / budget * 100
            for j, s in enumerate(shares):
                ax.barh(row, s, left=left, color=CH_COL[j], height=0.62, edgecolor="white", linewidth=2,
                        label=names[j] if row == 0 else None)
                if s >= 9:
                    ax.text(left + s / 2, row, f"{s:.0f}", ha="center", va="center", fontsize=7, color="white")
                left += s
        ax.set_yticks(range(len(labels)), labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("share of budget (%)", fontsize=8, color=MUTED)
        ax.set_title(f"weekly budget {budget/1e3:,.0f} k€", loc="left", fontsize=10, color=INK)
        _style(ax)
        ax.grid(False)
    handles, lbls = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.08))
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def chart_regret(regrets, path):
    fig, axes = plt.subplots(1, len(regrets), figsize=(11, 3.8), constrained_layout=True)
    for ax, (budget, reg) in zip(np.atleast_1d(axes), regrets.items()):
        rows, cols = list(reg), list(next(iter(reg.values())))
        m = np.array([[reg[r][c] for c in cols] for r in rows])
        ax.imshow(m, cmap="Blues", vmin=0, vmax=max(1.0, m.max()), aspect="auto")
        for i in range(len(rows)):
            for j in range(len(cols)):
                ax.text(j, i, f"{m[i, j]:.1f}", ha="center", va="center", fontsize=8,
                        color="white" if m[i, j] > 0.6 * max(1.0, m.max()) else INK)
        ax.set_xticks(range(len(cols)), [("real world\n(NBD)" if c == "truth" else f"world where\n{c} is right") for c in cols], fontsize=7)
        ax.set_yticks(range(len(rows)), [f"plan: {r}" for r in rows], fontsize=7)
        ax.set_title(f"reach lost (points), budget {budget/1e3:,.0f} k€", loc="left", fontsize=10, color=INK)
        ax.tick_params(length=0, colors=MUTED)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def chart_sweep(sweep, path):
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    b = np.array(sweep["budgets"]) / 1e3
    for p in ("hill", "log", "exp", "robust"):
        ax.plot(b, sweep["loss_vs_truth"][p], color=COL[p], lw=2, marker="o", ms=3, label=p)
    ax.axvline(400, color=MUTED, lw=1, ls=":")
    ax.text(405, ax.get_ylim()[1] * 0.92, "sum of observed\nmaximum spends", fontsize=7, color=MUTED, va="top")
    ax.set_xlabel("weekly budget (k€)", fontsize=8, color=MUTED)
    ax.set_ylabel("reach lost vs best true plan (points)", fontsize=8, color=MUTED)
    ax.set_title("How much each curve choice costs, as the budget grows", loc="left", fontsize=10, color=INK)
    _style(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------- report

def _table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def run(quick: bool = False) -> dict:
    DOCS.mkdir(exist_ok=True)
    names = [c.name for c in synth.CHANNELS]
    data = synth.observe()
    fits = {n: curves.fit_all(*data[n]) for n in names}
    n_starts = 6 if quick else 12

    all_plans, regrets = {}, {}
    for budget in BUDGETS_REF:
        plans, worlds = plan_set(fits, budget, n_starts)
        all_plans[budget] = plans
        regrets[budget] = regret_matrix(plans, worlds, budget, n_starts)

    budgets = list(range(100_000, 1_600_001, 100_000))
    if quick:
        budgets = [200_000, 600_000, 1_200_000]
    sweep = {"budgets": budgets, "loss_vs_truth": {p: [] for p in ("hill", "log", "exp", "robust")}}
    for budget in budgets:
        plans, worlds = plan_set(fits, budget, n_starts)
        truth = worlds["truth"]
        best = op.combined(truth, plans["truth (oracle)"])
        for p in sweep["loss_vs_truth"]:
            sweep["loss_vs_truth"][p].append(100 * (best - op.combined(truth, plans[p])))

    n_boot = 5 if quick else 50
    boot = bootstrap(data, BUDGETS_REF[0], n_boot)

    chart_curves(data, fits, DOCS / "curves.png")
    chart_allocation(all_plans, DOCS / "allocation.png")
    chart_regret(regrets, DOCS / "regret.png")
    chart_sweep(sweep, DOCS / "budget_sweep.png")

    results = {
        "settings": {"seed": synth.SEED, "weeks": synth.WEEKS, "noise": synth.NOISE,
                     "universe": synth.UNIVERSE, "quick": quick, "n_boot": n_boot},
        "fits": {n: {c: {"params": f.params, "r2": f.r2, "rmse": f.rmse, "aic": f.aic}
                     for c, f in fits[n].items()} for n in names},
        "plans": {str(b): {p: (x / b).tolist() for p, x in pl.items()} for b, pl in all_plans.items()},
        "regret_points": {str(b): r for b, r in regrets.items()},
        "sweep": sweep,
        "bootstrap_shares_p5_p95": {c: {"p5": np.percentile(v, 5, axis=0).tolist(),
                                        "p95": np.percentile(v, 95, axis=0).tolist()} for c, v in boot.items()},
    }
    (DOCS / "results.json").write_text(json.dumps(results, indent=2))

    md = ["# Results", "",
          f"Generated by `python experiment.py{' --quick' if quick else ''}` "
          f"(seed {synth.SEED}, {synth.WEEKS} weeks, {synth.NOISE:.0%} noise). Synthetic data only.", "",
          "## 1. Fit quality per channel", "",
          _table(["channel", "curve", "R²", "RMSE (points)", "AIC"],
                 [[n, c, f"{f.r2:.4f}", f"{f.rmse*100:.2f}", f"{f.aic:.1f}"] for n in names for c, f in fits[n].items()]),
          ""]
    for b, plans in all_plans.items():
        md += [f"## 2. Budget split, weekly budget {b/1e3:,.0f} k€ (% of budget)", "",
               _table(["plan"] + names + ["true combined reach (%)"],
                      [[p] + [f"{s:.1f}" for s in x / b * 100] +
                       [f"{op.combined(truth_responses(), x)*100:.2f}"] for p, x in plans.items()]), ""]
        reg = regrets[b]
        cols = list(next(iter(reg.values())))
        md += [f"### Reach lost (points) at {b/1e3:,.0f} k€: rows = plan, columns = world", "",
               _table(["plan"] + cols, [[p] + [f"{reg[p][c]:.2f}" for c in cols] for p in reg]), ""]
    md += ["## 3. Budget sweep: reach lost vs the best true plan (points)", "",
           _table(["budget (k€)"] + list(sweep["loss_vs_truth"]),
                  [[f"{b/1e3:,.0f}"] + [f"{sweep['loss_vs_truth'][p][i]:.2f}" for p in sweep["loss_vs_truth"]]
                   for i, b in enumerate(budgets)]), "",
           f"## 4. Bootstrap ({n_boot} resamples of the weeks), budget {BUDGETS_REF[0]/1e3:,.0f} k€: "
           "5th–95th percentile of each channel's share (%)", "",
           _table(["curve"] + names,
                  [[c] + [f"{lo*100:.0f}–{hi*100:.0f}" for lo, hi in
                          zip(np.percentile(v, 5, axis=0), np.percentile(v, 95, axis=0))] for c, v in boot.items()]),
           ""]
    (DOCS / "results.md").write_text("\n".join(md), encoding="utf-8")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true", help="fewer budgets and resamples (for CI)")
    run(ap.parse_args().quick)
    print(f"written to {DOCS}")
