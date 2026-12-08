"""Toy three-pool annual carbon model with harvests and boom regimes.

Scenario of claude-context/pro-multinomial-plan.md, section 1.

State x = (C_l, C_w, C_s) [kg C m^-2], one step = one year:
    NPP  = N (1 - exp(-c C_l))
    C_l' = C_l + alpha NPP - C_l / tau_l
    C_w' = C_w + (1 - alpha) NPP - C_w / tau_w
    C_s' = C_s + C_l / tau_l + C_w / tau_w - C_s / tau_s
plus process noise N(0, Q).

Truth adds two things:
  * a boom regime (Markov chain) in which N -> boom_npp * N and
    tau_w -> boom_tau_w * tau_w, so wood grows faster than the filters expect;
    no filter models this (misspecification). See claude-context/m1-m2-findings.md
    for why a boom replaced the originally planned drought;
  * harvests with probability p per year, retaining a fraction f ~ Beta of leaf and
    wood and moving `to_soil` of the removed carbon to soil (the MKF models this).
Only wood is observed: y = C_w + N(0, obs_sd^2).
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class CarbonParams:
    npp_max: float = 1.2      # N
    c: float = 3.0            # light-interception coefficient
    alpha: float = 0.3        # allocation to leaf
    tau_l: float = 2.0        # residence times [yr]
    tau_w: float = 20.0
    tau_s: float = 20.0
    q_sd: tuple = (0.05, 0.1, 0.1)   # process noise sd per pool (leaf, wood, soil)
    obs_sd: float = 1.0
    floor: float = 1e-3       # truth pools are kept >= floor


@dataclass(frozen=True)
class Scenario:
    harvests: bool = True     # harvests in the truth
    booms: bool = True        # boom regimes in the truth
    p_harvest: float = 0.03   # true harvest probability (also the filters' prior)
    f_a: float = 0.3          # retained fraction f ~ Beta(f_a, f_b): mean 0.1, sd 0.15
    f_b: float = 2.7
    to_soil: float = 0.25
    p_stay_normal: float = 0.95
    p_stay_boom: float = 0.8
    boom_npp: float = 2.0     # NPP multiplier in boom years
    boom_tau_w: float = 2.0   # wood residence-time multiplier in boom years
    n_years: int = 100


def step_mean(x, prm: CarbonParams, npp_scale=1.0, tau_w_scale=1.0):
    """Deterministic annual map. NPP uses max(C_l, 0) so linearisation stays sane."""
    cl, cw, cs = x[0], x[1], x[2]
    npp = prm.npp_max * npp_scale * (1.0 - jnp.exp(-prm.c * jnp.maximum(cl, 0.0)))
    tau_w = prm.tau_w * tau_w_scale
    lit_l, lit_w = cl / prm.tau_l, cw / tau_w
    return jnp.stack([
        cl + prm.alpha * npp - lit_l,
        cw + (1.0 - prm.alpha) * npp - lit_w,
        cs + lit_l + lit_w - cs / prm.tau_s,
    ])


def harvest(x, f, sc: Scenario):
    """Retain fraction f of leaf and wood; move `to_soil` of the removed carbon to soil."""
    removed = (1.0 - f) * (x[0] + x[1])
    return jnp.stack([f * x[0], f * x[1], x[2] + sc.to_soil * removed])


def steady_state(prm: CarbonParams, n_iter=3000):
    x = jnp.array([0.5, 10.0, 10.0])
    return jax.lax.fori_loop(0, n_iter, lambda _, x: step_mean(x, prm), x)


def Q_matrix(prm: CarbonParams):
    return jnp.diag(jnp.array(prm.q_sd) ** 2)


H = jnp.array([[0.0, 1.0, 0.0]])  # wood only


def simulate(key, prm: CarbonParams, sc: Scenario, x0):
    """Returns dict of truth x (T,3), y (T,1), boom (T,), harvest (T,), f (T,)."""
    T = sc.n_years
    k_reg, k_h, k_f, k_q, k_y = jax.random.split(key, 5)
    u_reg = jax.random.uniform(k_reg, (T,))
    is_h = (jax.random.uniform(k_h, (T,)) < sc.p_harvest) & sc.harvests
    f = jax.random.beta(k_f, sc.f_a, sc.f_b, (T,))
    eps = jax.random.normal(k_q, (T, 3)) * jnp.array(prm.q_sd)

    def step(carry, inp):
        x, bm = carry
        u, h, fi, e = inp
        stay = jnp.where(bm, sc.p_stay_boom, sc.p_stay_normal)
        bm = jnp.where(u < stay, bm, ~bm) & sc.booms
        x = step_mean(x, prm,
                      jnp.where(bm, sc.boom_npp, 1.0),
                      jnp.where(bm, sc.boom_tau_w, 1.0)) + e
        x = jnp.where(h, harvest(x, fi, sc), x)
        x = jnp.maximum(x, prm.floor)
        return (x, bm), (x, bm)

    _, (xs, boom) = jax.lax.scan(step, (x0, jnp.bool_(False)), (u_reg, is_h, f, eps))
    y = xs @ H.T + prm.obs_sd * jax.random.normal(k_y, (T, 1))
    return dict(x=xs, y=y, boom=boom, harvest=is_h, f=f)
