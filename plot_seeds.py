"""Stack the per-seed L_t curves saved by run_lorenz96.py into one figure.

    python plot_seeds.py figures/seeds/seed*.npz --out figures/fig3_lorenz96_seeds.png
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from run_lorenz96 import EKF_COLOR, PRO_COLOR, shade_misspecified


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default="figures/fig3_lorenz96_seeds.png")
    args = ap.parse_args()

    files = sorted(args.files)
    fig, axes = plt.subplots(len(files), 1, figsize=(7.5, 1.7 * len(files)), sharex=True, sharey=True)
    for ax, fn in zip(np.atleast_1d(axes), files):
        r = np.load(fn)
        x = np.arange(1, len(r["L_ekf"]) + 1) / 1000.0
        shade_misspecified(ax, x, r["modes"])
        ax.plot(x, r["L_ekf"], color=EKF_COLOR, lw=1.0, label="EKF")
        ax.plot(x, r["L_pro"], color=PRO_COLOR, lw=1.0, label="EKF-PrO")
        ax.set_yscale("log")
        ax.set_ylim(1e-1, 1e2)
        ax.set_xlim(0, x[-1])
        ax.set_ylabel(r"$L_t$")
        ax.grid(True, which="major", color="#dddddd", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.text(0.005, 0.95, f"{Path(fn).stem}   mean L_t: EKF {r['L_ekf'].mean():.2f}, "
                f"EKF-PrO {r['L_pro'].mean():.2f}", transform=ax.transAxes, va="top", fontsize=8)
    ax.set_xlabel(r"Time $t$ ($\times 10^3$ steps)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.45), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200, bbox_inches="tight")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
