"""Milestones M1 + M2 of claude-context/pro-multinomial-plan.md.

Runs EKF, PrO-EKF and the simplified Multinomial EnKF (MKF) on the 2x2 carbon design
(harvests on/off x droughts on/off), wood-only observations, process error known.

    python run_carbon.py --seeds 0:100 --out figures/carbon
"""
import argparse
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from prokf.carbon import H, CarbonParams, Scenario, Q_matrix, harvest, simulate, steady_state, step_mean  # noqa: E402
from prokf.filters import ProConfig, run_ekf, run_ekf_pro  # noqa: E402
from prokf.metrics import as_mixture, score_run  # noqa: E402
from prokf.mkf import run_mkf  # noqa: E402

CELLS = {
    "A_well_specified": dict(harvests=False, droughts=False),
    "B_disturbance_only": dict(harvests=True, droughts=False),
    "C_misspec_only": dict(harvests=False, droughts=True),
    "D_both": dict(harvests=True, droughts=True),
}
METHODS = ("EKF", "PrO-EKF", "MKF")
POOLS = ("leaf", "wood", "soil")


def make_run_seed(prm: CarbonParams, sc: Scenario, n_ens: int, pro_cfg: ProConfig):
    xss = steady_state(prm)
    Q = Q_matrix(prm)
    R = jnp.array([[prm.obs_sd**2]])
    P0 = jnp.diag(jnp.array([0.1, 1.0, 1.0]) ** 2)
    f = lambda x: step_mean(x, prm)
    h = lambda x: H @ x

    def disturb(key, x):
        return harvest(x, jax.random.beta(key, sc.f_a, sc.f_b), sc)

    def run_seed(seed):
        k_sim, k_x0, k_mkf = jax.random.split(jax.random.PRNGKey(seed), 3)
        x0 = xss + jax.random.multivariate_normal(k_x0, jnp.zeros(3), P0)
        d = simulate(k_sim, prm, sc, x0)
        ys = d["y"]
        m0 = xss
        ekf = run_ekf(f, h, Q, R, m0, P0, ys)
        pro = run_ekf_pro(f, h, Q, R, m0, P0, ys, pro_cfg)
        mkf = run_mkf(k_mkf, f, disturb, Q, H, R, m0, P0, ys, sc.p_harvest, n_ens)

        out = dict(x=d["x"], y=ys, drought=d["drought"], harvest=d["harvest"])
        for name, r in (("EKF", ekf), ("PrO-EKF", pro)):
            an, pr = as_mixture(r.means, r.covs), as_mixture(r.pred_means, r.pred_covs)
            out[name] = score_run(an, pr, d["x"], ys, H, R)
            out[name]["mean"] = r.means
            out[name]["sd"] = jnp.sqrt(jnp.diagonal(r.covs, axis1=1, axis2=2))
        an = (mkf.weights, mkf.means, mkf.covs)
        pr = (mkf.pred_weights, mkf.pred_means, mkf.pred_covs)
        out["MKF"] = score_run(an, pr, d["x"], ys, H, R)
        out["MKF"]["mean"] = jnp.einsum("tk,tkd->td", mkf.weights, mkf.means)
        out["MKF"]["p_dist"] = mkf.weights[:, 1]
        return out

    return run_seed


# ----------------------------------------------------------------------------- #
# Aggregation
# ----------------------------------------------------------------------------- #
def windows(harvest, drought, after=5):
    """post_harvest: harvest year and the `after - 1` years following it."""
    S, T = harvest.shape
    post = np.zeros_like(harvest)
    for lag in range(after):
        post[:, lag:] |= harvest[:, : T - lag]
    return dict(all=np.ones_like(harvest), post_harvest=post,
                drought=drought & ~post, quiet=~drought & ~post)


def per_seed(vals, mask):
    """Mean over the time steps in mask, per seed (nan when the window is empty)."""
    m = mask.astype(float)
    if vals.ndim == 3:
        m = m[..., None]
    n = m.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, (vals * m).sum(1) / n, np.nan)


def summarise(res):
    """Per-seed metrics for each method and window."""
    wins = windows(res["harvest"], res["drought"])
    rows = {}
    for meth in METHODS:
        r = res[meth]
        for wname, mask in wins.items():
            rows[(meth, wname)] = dict(
                rmse=np.sqrt(per_seed(r["sq_err"], mask)),          # (S, 3)
                cover95=per_seed(r["in95"].astype(float), mask),     # (S, 3)
                logpred=per_seed(r["logpred"], mask),                # (S,)
                crps=per_seed(r["crps"], mask),
                pit_in95=per_seed(((r["pit"] > 0.025) & (r["pit"] < 0.975)).astype(float), mask),
            )
    return rows


def detection(res):
    p = res["MKF"]["p_dist"]
    h, dr = res["harvest"], res["drought"]
    nxt = np.concatenate([p[:, 1:], np.zeros((p.shape[0], 1))], axis=1)
    out = dict(n_harvest=int(h.sum()))
    out["hit_same_year"] = float((p[h] > 0.5).mean()) if h.any() else np.nan
    out["hit_by_next_year"] = float((np.maximum(p, nxt)[h] > 0.5).mean()) if h.any() else np.nan
    non = ~h
    # the year after a harvest legitimately keeps some disturbed weight: exclude it
    after_h = np.zeros_like(h)
    after_h[:, 1:] = h[:, :-1]
    quiet = non & ~after_h
    out["false_alarm_drought"] = float((p[quiet & dr] > 0.5).mean()) if (quiet & dr).any() else np.nan
    out["false_alarm_normal"] = float((p[quiet & ~dr] > 0.5).mean()) if (quiet & ~dr).any() else np.nan
    out["n_drought_years"] = int((quiet & dr).sum())
    out["n_normal_years"] = int((quiet & ~dr).sum())
    return out


def fmt(a):
    a = a[~np.isnan(a)]
    if a.size == 0:
        return "–"
    q1, q2, q3 = np.percentile(a, [25, 50, 75])
    return f"{q2:.2f} [{q1:.2f}, {q3:.2f}]"


def write_report(all_rows, all_det, path, seeds, regime=""):
    L = [f"# Carbon scenario, M1 + M2 results\n", regime + "\n",
         f"Seeds {seeds[0]}–{seeds[-1]} ({len(seeds)} per cell). Median [IQR] over seeds of the "
         "per-seed average within each window. Windows: `post_harvest` = harvest year + 4 "
         "following years; `drought` / `quiet` exclude post-harvest years.\n"]
    for cell, rows in all_rows.items():
        L.append(f"\n## {cell}\n")
        L.append("| window | method | RMSE leaf | RMSE wood | RMSE soil | log pred. y | CRPS y | "
                 "95% cover leaf | wood | soil | y PIT in 95% |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for w in ("all", "post_harvest", "drought", "quiet"):
            for m in METHODS:
                r = rows[(m, w)]
                if np.all(np.isnan(r["logpred"])):
                    continue
                L.append(f"| {w} | {m} | " + " | ".join(
                    [fmt(r["rmse"][:, i]) for i in range(3)]
                    + [fmt(r["logpred"]), fmt(r["crps"])]
                    + [fmt(r["cover95"][:, i]) for i in range(3)] + [fmt(r["pit_in95"])]) + " |")
        d = all_det[cell]
        L.append(f"\nMKF disturbance calls (P(z=1) > 0.5): {d['n_harvest']} harvests; "
                 f"hit same year {d['hit_same_year']:.2f}, by next year {d['hit_by_next_year']:.2f}; "
                 f"false alarms in drought years {d['false_alarm_drought']:.3f} "
                 f"(n={d['n_drought_years']}), in normal years {d['false_alarm_normal']:.3f} "
                 f"(n={d['n_normal_years']}).\n")
    Path(path).write_text("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0:100")
    ap.add_argument("--n-ens", type=int, default=200)
    ap.add_argument("--out", default="figures/carbon")
    ap.add_argument("--regime-npp", type=float, default=0.4,
                    help="NPP multiplier in the misspecified regime (<1 drought, >1 boom)")
    ap.add_argument("--regime-tau-w", type=float, default=0.5,
                    help="wood residence-time multiplier in the misspecified regime")
    ap.add_argument("--cells", default=",".join(CELLS))
    args = ap.parse_args()
    a, b = map(int, args.seeds.split(":"))
    seeds = np.arange(a, b)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    prm = CarbonParams()
    all_rows, all_det = {}, {}
    for cell in args.cells.split(","):
        sc = Scenario(**CELLS[cell], drought_npp=args.regime_npp, drought_tau_w=args.regime_tau_w)
        run_seed = jax.jit(jax.vmap(make_run_seed(prm, sc, args.n_ens, ProConfig())))
        t0 = time.time()
        res = jax.tree.map(np.asarray, run_seed(jnp.asarray(seeds)))
        print(f"{cell}: {time.time() - t0:.1f}s")
        np.savez_compressed(out / f"{cell}.npz", seeds=seeds,
                            **{k: v for k, v in res.items() if not isinstance(v, dict)},
                            **{f"{m}__{k}": v for m in METHODS for k, v in res[m].items()})
        all_rows[cell] = summarise(res)
        all_det[cell] = detection(res)
    write_report(all_rows, all_det, out / "summary.md", seeds,
                 f"Misspecified regime: NPP x{args.regime_npp}, wood residence time x{args.regime_tau_w}.")
    print(f"wrote {out / 'summary.md'}")


if __name__ == "__main__":
    main()
