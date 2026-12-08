"""Simplified Multinomial Ensemble Kalman filter (claude-context/disturb-multi-enkf.tex).

One assimilation step, with K = 2 classes (k = 0 undisturbed, k = 1 harvest):
  1. Resample an ensemble {x^j}_{j=1}^J from the previous analysis mixture Q.
  2. Push every member through the process model. The first half get process error
     N(0, Q) (undisturbed); the second half get the disturbance model (harvest).
  3. Fit one Gaussian N(m_k, C_k) to each half (sample mean / covariance).
  4. Forecast mixture: sum_k pi_k N(m_k, C_k), with pi = (1 - p, p) the prior
     disturbance probabilities.
  5. Kalman analysis of each component; weights w_k ∝ pi_k N(y; H m_k, S_k).
The process error Q is known (no tau learning, no bias correction).
"""
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
from jax.scipy.stats import multivariate_normal as mvn


class MixtureResult(NamedTuple):
    weights: jax.Array      # (T, K) analysis weights w_k
    means: jax.Array        # (T, K, d) analysis component means
    covs: jax.Array         # (T, K, d, d) analysis component covariances
    pred_weights: jax.Array  # (T, K) forecast weights pi_k
    pred_means: jax.Array   # (T, K, d)
    pred_covs: jax.Array    # (T, K, d, d)


def _sample_mixture(key, w, mus, covs, n, jitter=1e-10):
    k_c, k_z = jax.random.split(key)
    comp = jax.random.choice(k_c, w.shape[0], (n,), p=w)
    d = mus.shape[-1]
    chol = jnp.linalg.cholesky(covs + jitter * jnp.eye(d))
    z = jax.random.normal(k_z, (n, d))
    return mus[comp] + jnp.einsum("nij,nj->ni", chol[comp], z)


def _moments(x, jitter=1e-8):
    m = x.mean(0)
    xc = x - m
    C = xc.T @ xc / (x.shape[0] - 1)
    return m, 0.5 * (C + C.T) + jitter * jnp.eye(x.shape[1])


def kalman_analysis(m, C, H, R, y):
    S = H @ C @ H.T + R
    cS = jsl.cho_factor(S, lower=True)
    K = jsl.cho_solve(cS, H @ C).T
    mu = m + K @ (y - H @ m)
    Sig = C - K @ S @ K.T
    loglik = mvn.logpdf(y, H @ m, S)
    return mu, 0.5 * (Sig + Sig.T), loglik


def run_mkf(key, f: Callable, disturb: Callable, Q, H, R, m0, P0, ys, p_dist, n_ens=200):
    """f(x): deterministic process model. disturb(key, x): one disturbed member."""
    d = m0.shape[0]
    half = n_ens // 2
    log_pi = jnp.log(jnp.array([1.0 - p_dist, p_dist]))
    q_chol = jnp.linalg.cholesky(Q)

    def step(carry, inp):
        w, mus, covs = carry
        y, k = inp
        k_s, k_q, k_d = jax.random.split(k, 3)
        x = _sample_mixture(k_s, w, mus, covs, n_ens)          # 1. resample from Q
        xf = jax.vmap(f)(x)                                      # 2. process model
        x_u = xf[:half] + jax.random.normal(k_q, (half, d)) @ q_chol.T
        x_d = jax.vmap(disturb)(jax.random.split(k_d, n_ens - half), xf[half:])
        m_u, C_u = _moments(x_u)                                 # 3. fit components
        m_d, C_d = _moments(x_d)
        pm, pC = jnp.stack([m_u, m_d]), jnp.stack([C_u, C_d])
        mu, Sig, ll = jax.vmap(kalman_analysis, (0, 0, None, None, None))(pm, pC, H, R, y)
        logw = log_pi + ll                                       # 5. reweight
        w_new = jnp.exp(logw - jax.scipy.special.logsumexp(logw))
        return (w_new, mu, Sig), (w_new, mu, Sig, jnp.exp(log_pi), pm, pC)

    w0 = jnp.array([1.0, 0.0])
    init = (w0, jnp.stack([m0, m0]), jnp.stack([P0, P0]))
    keys = jax.random.split(key, ys.shape[0])
    _, out = jax.lax.scan(step, init, (ys, keys))
    return MixtureResult(*out)
