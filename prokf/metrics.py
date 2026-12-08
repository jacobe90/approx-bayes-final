"""Per-time-step scores for Gaussian-mixture filters (a single Gaussian is K = 1).

All functions take one time step's mixture and are vmapped over time and seeds.
"""
import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp
from jax.scipy.stats import norm


def as_mixture(means, covs):
    """Lift single-Gaussian filter output (T, d), (T, d, d) to K = 1 mixtures."""
    T = means.shape[0]
    return jnp.ones((T, 1)), means[:, None], covs[:, None]


def mixture_mean(w, mus):
    return jnp.einsum("k,kd->d", w, mus)


def marginal_cdf(w, mus, covs, v):
    """Per-dimension CDF of the mixture marginals at v (shape (d,))."""
    sd = jnp.sqrt(jnp.diagonal(covs, axis1=-2, axis2=-1))       # (K, d)
    return jnp.einsum("k,kd->d", w, norm.cdf((v[None] - mus) / sd))


def y_predictive(w, mus, covs, H, R):
    """1-D observation predictive: component means and sds of H x + noise."""
    m = (mus @ H.T)[:, 0]
    s = jnp.sqrt(jnp.einsum("ij,kjl,il->k", H, covs, H) + R[0, 0])
    return w, m, s


def mix_logpdf(w, m, s, y):
    return logsumexp(jnp.log(jnp.maximum(w, 1e-300)) + norm.logpdf(y, m, s))


def mix_cdf(w, m, s, y):
    return jnp.sum(w * norm.cdf((y - m) / s))


def _A(mu, var):
    sd = jnp.sqrt(var)
    z = mu / sd
    return 2 * sd * norm.pdf(z) + mu * (2 * norm.cdf(z) - 1)


def mix_crps(w, m, s, y):
    """Closed-form CRPS of a 1-D Gaussian mixture (Grimit et al., 2006)."""
    t1 = jnp.sum(w * _A(y - m, s**2))
    t2 = jnp.sum(w[:, None] * w[None] * _A(m[:, None] - m[None], s[:, None] ** 2 + s[None] ** 2))
    return t1 - 0.5 * t2


def step_scores(an_w, an_mu, an_cov, pr_w, pr_mu, pr_cov, x_true, y, H, R):
    """Scores for one time step. Returns a dict of scalars / (d,) arrays."""
    mean = mixture_mean(an_w, an_mu)
    cdf_x = marginal_cdf(an_w, an_mu, an_cov, x_true)
    w, m, s = y_predictive(pr_w, pr_mu, pr_cov, H, R)
    yy = y[0]
    return dict(
        sq_err=(mean - x_true) ** 2,                    # (d,)
        in95=(cdf_x > 0.025) & (cdf_x < 0.975),         # (d,) truth inside 95% interval
        logpred=mix_logpdf(w, m, s, yy),                # one-step log predictive density
        crps=mix_crps(w, m, s, yy),
        pit=mix_cdf(w, m, s, yy),
    )


def score_run(an, pr, x_true, ys, H, R):
    """an, pr: (weights, means, covs) with leading time axis."""
    f = jax.vmap(step_scores, (0, 0, 0, 0, 0, 0, 0, 0, None, None))
    return f(*an, *pr, x_true, ys, H, R)
