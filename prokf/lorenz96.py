"""Misspecified Lorenz96 data-generating process (Section 3.3 / Appendix C.2).

Data-generating process (switching Euler-discretised Lorenz96):
    m_t        ~ Markov chain on {1, 2}, A = [[0.995, 0.005], [0.005, 0.995]]
    theta_{t+D} = theta_t + D * ((theta_{i+1} - theta_{i-2}) theta_{i-1} - theta_i + phi^{(m_t)}_i)
    y_t         ~ N(theta_t, 5 I)
with phi^{(1)} = 8 * 1 and phi^{(2)} ~ N(8 * 1, I) (drawn once).

Assumed state-space model (what the filters use):
    theta_{t+D} ~ N(theta_t + D * L96(theta_t; phi^{(1)}), Q)
    y_t         ~ N(theta_t, R)
where Q = D^2 I and R = 5I, so the filter's model is misspecified whenever m_t = 2.
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp


def lorenz96_drift(theta, phi):
    """d theta_i / dt = (theta_{i+1} - theta_{i-2}) theta_{i-1} - theta_i + phi_i (cyclic)."""
    return (jnp.roll(theta, -1) - jnp.roll(theta, 2)) * jnp.roll(theta, 1) - theta + phi


def euler_step(theta, phi, dt):
    return theta + dt * lorenz96_drift(theta, phi)


@dataclass(frozen=True)
class Lorenz96Config:
    d: int = 60
    dt: float = 0.002
    n_steps: int = 20_000
    forcing: float = 8.0
    obs_var: float = 5.0
    p_stay: float = 0.995


@dataclass(frozen=True)
class Lorenz96Data:
    theta: jax.Array   # (T, d) true latent states
    y: jax.Array       # (T, d) observations
    modes: jax.Array   # (T,) 0 = well-specified (phi1), 1 = misspecified (phi2)
    theta0: jax.Array  # (d,) initial state
    phi1: jax.Array
    phi2: jax.Array


def simulate(key, cfg: Lorenz96Config) -> Lorenz96Data:
    k_phi, k_init, k_mode, k_obs = jax.random.split(key, 4)
    d = cfg.d
    phi1 = cfg.forcing * jnp.ones(d)
    phi2 = phi1 + jax.random.normal(k_phi, (d,))
    phis = jnp.stack([phi1, phi2])

    # Initial state: a random perturbation of the (unstable) fixed point 8*1;
    # the system is chaotic from the outset. (Not specified in the paper.)
    theta0 = phi1 + jax.random.normal(k_init, (d,))

    # Markov chain of modes, starting in the well-specified mode.
    flips = jax.random.uniform(k_mode, (cfg.n_steps,)) > cfg.p_stay

    def step(carry, flip):
        theta, mode = carry
        mode = jnp.where(flip, 1 - mode, mode)
        theta = euler_step(theta, phis[mode], cfg.dt)
        return (theta, mode), (theta, mode)

    _, (theta, modes) = jax.lax.scan(step, (theta0, jnp.int32(0)), flips)
    y = theta + jnp.sqrt(cfg.obs_var) * jax.random.normal(k_obs, theta.shape)
    return Lorenz96Data(theta=theta, y=y, modes=modes, theta0=theta0, phi1=phi1, phi2=phi2)


def assumed_model(cfg: Lorenz96Config):
    """Return (f, h, Q, R) of the (misspecified) state-space model used by the filters."""
    phi1 = cfg.forcing * jnp.ones(cfg.d)
    f = lambda theta: euler_step(theta, phi1, cfg.dt)
    h = lambda theta: theta
    Q = cfg.dt**2 * jnp.eye(cfg.d)
    R = cfg.obs_var * jnp.eye(cfg.d)
    return f, h, Q, R
