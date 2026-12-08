"""Figures for the carbon M1 + M2 runs (reads the .npz files written by run_carbon.py).

    python plot_carbon.py figures/carbon/boom --regime-label boom
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from run_carbon import CELLS, METHODS, POOLS, windows

COLORS = {"EKF": "#2a9d8f", "PrO-EKF": "#b04fc8", "MKF": "#e07b00"}
SHADE = "#d9d3cc"


def load(path):
    z = np.load(path)
    res = {k: z[k] for k in ("x", "y", "drought", "harvest", "seeds")}
    for m in METHODS:
        res[m] = {k.split("__", 1)[1]: z[k] for k in z.files if k.startswith(m + "__")}
    return res


def shade(ax, regime):
    edges = np.flatnonzero(np.diff(np.concatenate([[0], regime.astype(int), [0]])))
    for a, b in zip(edges[::2], edges[1::2]):
        ax.axvspan(a - 0.5, b - 0.5, color=SHADE, lw=0, zorder=0)


def showcase(res, out, regime_label):
    """Pick a seed with a harvest in years 20-80 and at least 15 regime years."""
    h, dr = res["harvest"], res["drought"]
    ok = [i for i in range(len(h)) if h[i, 20:80].any() and dr[i].sum() >= 15]
    i = ok[0]
    t = np.arange(h.shape[1])
    fig, axes = plt.subplots(5, 1, figsize=(8, 9.5), sharex=True,
                             gridspec_kw=dict(height_ratios=[1.3, 1, 1, 1, 0.7]))
    for ax in axes:
        shade(ax, dr[i])
        for th in np.flatnonzero(h[i]):
            ax.axvline(th, color="k", lw=0.8, ls=":")
    order = (1, 0, 2)  # wood (observed) first
    for ax, p in zip(axes[:3], order):
        ax.plot(t, res["x"][i, :, p], color="k", lw=1.6, label="truth")
        if p == 1:
            ax.plot(t, res["y"][i, :, 0], "o", ms=2.5, color="#888888", label="obs.")
        for m in METHODS:
            ax.plot(t, res[m]["mean"][i, :, p], color=COLORS[m], lw=1.1, label=m)
        ax.set_ylabel(f"{POOLS[p]}\n[kg C m$^{{-2}}$]")
    axes[0].legend(ncol=5, fontsize=8, loc="upper left", frameon=False)
    for m in METHODS:
        L = np.sqrt(res[m]["sq_err"][i].sum(-1))
        axes[3].plot(t, L, color=COLORS[m], lw=1.1)
    axes[3].set_yscale("log")
    axes[3].set_ylabel(r"$L_t=\|x_t-m_t\|$")
    axes[4].plot(t, res["MKF"]["p_dist"][i], color=COLORS["MKF"], lw=1.1)
    axes[4].set_ylim(-0.05, 1.05)
    axes[4].set_ylabel("MKF\nP(harvest)")
    axes[4].set_xlabel("year")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Cell D (harvests + {regime_label}), seed {res['seeds'][i]}: grey = {regime_label} "
                 "years, dotted = harvests", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def boxplots(results, out, regime_label):
    metrics = [("logpred", None, "log predictive density of y (higher is better)"),
               ("sq_err", 1, "RMSE wood (observed)"),
               ("sq_err", 2, "RMSE soil (unobserved)")]
    fig, axes = plt.subplots(len(metrics), len(results), figsize=(11, 7.5), sharey="row")
    for j, (cell, res) in enumerate(results.items()):
        wins = windows(res["harvest"], res["drought"])
        for r_, (key, pool, title) in enumerate(metrics):
            ax = axes[r_, j]
            data = []
            for m in METHODS:
                v = res[m][key]
                v = v[..., pool] if pool is not None else v
                per = (v * wins["all"]).mean(1)
                data.append(np.sqrt(per) if key == "sq_err" else per)
            bp = ax.boxplot(data, widths=0.6, patch_artist=True, showfliers=False)
            for patch, m in zip(bp["boxes"], METHODS):
                patch.set_facecolor(COLORS[m])
                patch.set_alpha(0.75)
            for med in bp["medians"]:
                med.set_color("k")
            ax.set_xticks([1, 2, 3], METHODS, fontsize=8)
            if key == "logpred":
                ax.set_ylim(-15, -1)
            else:
                ax.set_yscale("log")
            if j == 0:
                ax.set_ylabel(title, fontsize=8)
            if r_ == 0:
                ax.set_title(cell.replace("_", " ").replace("misspec", regime_label), fontsize=9)
            ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Per-seed averages over all years, 100 seeds (misspecified regime = {regime_label})",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def win_rates(results):
    """Paired win rate of PrO-EKF over MKF (fraction of seeds) on log predictive density."""
    lines = ["| cell | window | PrO-EKF beats MKF (log pred.) | MKF beats PrO-EKF (soil RMSE) |",
             "|---|---|---|---|"]
    for cell, res in results.items():
        wins = windows(res["harvest"], res["drought"])
        for w, mask in wins.items():
            n = mask.sum(1)
            ok = n > 0
            if not ok.any():
                continue
            lp = {m: (res[m]["logpred"] * mask).sum(1)[ok] / n[ok] for m in METHODS}
            se = {m: (res[m]["sq_err"][..., 2] * mask).sum(1)[ok] / n[ok] for m in METHODS}
            lines.append(f"| {cell} | {w} | {np.mean(lp['PrO-EKF'] > lp['MKF']):.2f} "
                         f"(n={ok.sum()}) | {np.mean(se['MKF'] < se['PrO-EKF']):.2f} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--regime-label", default="drought")
    args = ap.parse_args()
    folder = Path(args.folder)
    results = {c: load(folder / f"{c}.npz") for c in CELLS}
    showcase(results["D_both"], folder / "showcase_D.png", args.regime_label)
    boxplots(results, folder / "boxplots.png", args.regime_label)
    (folder / "win_rates.md").write_text(win_rates(results) + "\n")
    print(win_rates(results))


if __name__ == "__main__":
    main()
