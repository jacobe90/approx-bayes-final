"""Reproduce Figure 3: error L_t = ||theta_t - m_t|| for EKF vs EKF-PrO on the
misspecified Lorenz96 model (Section 3.3 / Appendix C.2).

    python run_lorenz96.py --seed 0 --out figures/fig3_lorenz96.png
"""
import argparse
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from prokf.filters import ProConfig, run_ekf, run_ekf_pro  # noqa: E402
from prokf.lorenz96 import Lorenz96Config, assumed_model, simulate  # noqa: E402

EKF_COLOR = "#2a9d8f"   # teal, as in the paper
PRO_COLOR = "#b04fc8"   # purple, as in the paper
SHADE = "#d9d3cc"


def shade_misspecified(ax, x, modes):
    """Grey background wherever the data-generating mode is the misspecified one."""
    modes = np.asarray(modes)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], modes, [0]])))
    for start, stop in zip(edges[::2], edges[1::2]):
        ax.axvspan(x[start], x[min(stop, len(x) - 1)], color=SHADE, lw=0, zorder=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-steps", type=int, default=20_000)
    ap.add_argument("--n-outer", type=int, default=3)
    ap.add_argument("--n-inner", type=int, default=50)
    ap.add_argument("--init-std", type=float, default=0.1,
                    help="std of the filters' initial-mean error (P0 = init_std^2 I)")
    ap.add_argument("--out", default="figures/fig3_lorenz96.png")
    args = ap.parse_args()

    cfg = Lorenz96Config(n_steps=args.n_steps)
    key_data, key_init = jax.random.split(jax.random.PRNGKey(args.seed))
    data = simulate(key_data, cfg)
    f, h, Q, R = assumed_model(cfg)

    m0 = data.theta0 + args.init_std * jax.random.normal(key_init, (cfg.d,))
    P0 = args.init_std**2 * jnp.eye(cfg.d)
    ys = data.y

    t0 = time.time()
    ekf = jax.jit(run_ekf, static_argnums=(0, 1))(f, h, Q, R, m0, P0, ys)
    ekf.means.block_until_ready()
    print(f"EKF      done in {time.time() - t0:6.1f}s")

    pro_cfg = ProConfig(n_outer=args.n_outer, n_inner=args.n_inner)
    t0 = time.time()
    pro = jax.jit(run_ekf_pro, static_argnums=(0, 1, 7))(f, h, Q, R, m0, P0, ys, pro_cfg)
    pro.means.block_until_ready()
    print(f"EKF-PrO  done in {time.time() - t0:6.1f}s")

    L_ekf = np.asarray(jnp.linalg.norm(data.theta - ekf.means, axis=1))
    L_pro = np.asarray(jnp.linalg.norm(data.theta - pro.means, axis=1))
    modes = np.asarray(data.modes)
    print(f"fraction of time misspecified: {modes.mean():.3f}")
    for name, L in [("EKF", L_ekf), ("EKF-PrO", L_pro)]:
        print(f"{name:8s} mean L_t = {L.mean():7.3f}   RMSE/dim = {np.sqrt((L**2).mean() / cfg.d):.3f}")

    # Time axis: the paper's Figure 3 runs 0..20 for N = 20,000 steps, i.e. thousands of steps.
    x = np.arange(1, cfg.n_steps + 1) / 1000.0
    fig, ax = plt.subplots(figsize=(7.5, 2.6))
    shade_misspecified(ax, x, modes)
    ax.plot(x, L_ekf, color=EKF_COLOR, lw=1.2, label="EKF")
    ax.plot(x, L_pro, color=PRO_COLOR, lw=1.2, label="EKF-PrO")
    ax.set_yscale("log")
    ax.set_ylim(1e-1, 6e1)
    ax.set_xlim(0, x[-1])
    ax.set_xlabel(r"Time $t$ ($\times 10^3$ steps)")
    ax.set_ylabel(r"$L_t$")
    ax.grid(True, which="major", color="#dddddd", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2, frameon=False)
    fig.tight_layout()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    np.savez(out.with_suffix(".npz"), L_ekf=L_ekf, L_pro=L_pro, modes=modes)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
