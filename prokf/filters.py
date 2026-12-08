"""EKF and (iterated) EKF-PrO for additive-noise state-space models

    x_k = f(x_{k-1}) + eps_k,  eps_k ~ N(0, Q)
    y_k = h(x_k)     + xi_k,   xi_k  ~ N(0, R)

The EKF-PrO update follows Section 2.2-2.4 and Appendix B (Algorithm 1) of
"Predictively-Oriented Kalman Filtering" (Shen, Duran-Martin, Oates, 2026).
"""
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import optax
import optax.tree_utils as otu


class FilterResult(NamedTuple):
    means: jax.Array       # (T, d) filtering means m_k
    covs: jax.Array        # (T, d, d) filtering covariances P_k
    pred_means: jax.Array  # (T, d) forecast means m~_k
    pred_covs: jax.Array   # (T, d, d) forecast covariances P~_k


def _sym(P):
    return 0.5 * (P + P.T)


def ekf_predict(f, Q, m, P):
    F = jax.jacfwd(f)(m)
    return f(m), _sym(F @ P @ F.T + Q)


# --------------------------------------------------------------------------- #
# EKF
# --------------------------------------------------------------------------- #
def ekf_update(h, R, m_pred, P_pred, y):
    H = jax.jacfwd(h)(m_pred)
    S = H @ P_pred @ H.T + R
    cS = jsl.cho_factor(S, lower=True)
    K = jsl.cho_solve(cS, H @ P_pred).T  # P H^T S^{-1}
    m = m_pred + K @ (y - h(m_pred))
    P = P_pred - K @ S @ K.T
    return m, _sym(P)


def run_ekf(f, h, Q, R, m0, P0, ys) -> FilterResult:
    def step(carry, y):
        m, P = carry
        m_pred, P_pred = ekf_predict(f, Q, m, P)
        m, P = ekf_update(h, R, m_pred, P_pred, y)
        return (m, P), (m, P, m_pred, P_pred)

    _, out = jax.lax.scan(step, (m0, P0), ys)
    return FilterResult(*out)


# --------------------------------------------------------------------------- #
# EKF-PrO
# --------------------------------------------------------------------------- #
class ProConfig(NamedTuple):
    n_outer: int = 3        # DoC (majorise-minimise) iterations
    n_inner: int = 50       # max L-BFGS iterations per DoC step
    gtol: float = 1e-4      # gradient-norm tolerance for L-BFGS
    rtol: float = 1e-7      # relative-improvement ("stalling") tolerance
    patience: int = 3       # consecutive stalled iterations before stopping


def _tril_to_mat(params, d, idx):
    """Unconstrained vector -> lower-triangular L with positive diagonal."""
    L = jnp.zeros((d, d)).at[idx].set(params)
    diag = jnp.diag(L)
    return L - jnp.diag(diag) + jnp.diag(jnp.exp(diag))


def _lbfgs_minimise(fun, x0, cfg: ProConfig):
    """L-BFGS with the stopping rule of Appendix B (max iters, gtol, rtol/patience)."""
    opt = optax.lbfgs()
    vg = optax.value_and_grad_from_state(fun)

    def cond(carry):
        _, state, it, stall, _ = carry
        g = otu.tree_get(state, "grad")
        gnorm = otu.tree_norm(g)
        return (it == 0) | ((it < cfg.n_inner) & (gnorm > cfg.gtol) & (stall < cfg.patience))

    def body(carry):
        x, state, it, stall, f_prev = carry
        value, grad = vg(x, state=state)
        updates, state = opt.update(grad, state, x, value=value, grad=grad, value_fn=fun)
        x = optax.apply_updates(x, updates)
        f_new = otu.tree_get(state, "value")
        rel = (value - f_new) / jnp.maximum(1.0, jnp.abs(value))
        stall = jnp.where(rel <= cfg.rtol, stall + 1, 0)
        return x, state, it + 1, stall, f_new

    init = (x0, opt.init(x0), 0, 0, jnp.inf)
    x, *_ = jax.lax.while_loop(cond, body, init)
    return x


def pro_update(h, R, m_pred, P_pred, y, cfg: ProConfig = ProConfig()):
    """One EKF-PrO update step (Algorithm 1, lines 2-10).

    Minimises, over Gaussian q = N(m, P),
        -log int p(y|x) q(x) dx + KL(q || N(m_pred, P_pred))
    with h linearised at the current mean iterate m*_k (iterated EKF style).

    Using the DoC majoriser of Appendix B, each outer step solves the convex problem
        phi(P; P_t) = 1/2 [ tr((P~^{-1} + H^T S_t^{-1} H) P) - log|P|
                            + v^T (H P H^T + R + H P~ H^T)^{-1} v ]
    with S_t = H P_t H^T + R and v = y - h(m*) - H (m~ - m*), parametrised as
    P = C L L^T C^T where C = chol(P~) and L is lower triangular (positive diagonal).
    """
    d = m_pred.shape[0]
    idx = jnp.tril_indices(d)
    C = jnp.linalg.cholesky(P_pred)

    def linearise(m_lin):
        H = jax.jacfwd(h)(m_lin)
        v = y - h(m_lin) - H @ (m_pred - m_lin)  # v_k(m~) from (13)
        return H, v

    def mean_given_P(P, H, v):
        # m*(P) = m~ + P~ H^T (S(P) + H P~ H^T)^{-1} v   (Prop. 2)
        M = H @ P @ H.T + R + H @ P_pred @ H.T
        return m_pred + P_pred @ H.T @ jnp.linalg.solve(M, v)

    def outer(carry, _):
        params, m_lin = carry
        H, v = linearise(m_lin)
        L_t = _tril_to_mat(params, d, idx)
        P_t = C @ L_t @ L_t.T @ C.T
        S_t = H @ P_t @ H.T + R
        HC = H @ C
        G = HC.T @ jnp.linalg.solve(S_t, HC)       # C^T H^T S_t^{-1} H C
        base = R + H @ P_pred @ H.T

        def phi(p):
            L = _tril_to_mat(p, d, idx)
            # tr(P~^{-1} P) = ||L||_F^2 ;  log|P| = const + 2 sum log diag(L)
            tr_prior = jnp.sum(L**2)
            logdet = 2.0 * jnp.sum(p[_diag_pos(d)])
            tr_lin = jnp.sum(L * (G @ L))            # tr(S_t^{-1} H P H^T)
            B = HC @ L
            M = B @ B.T + base
            cM = jnp.linalg.cholesky(M)
            w = jsl.solve_triangular(cM, v, lower=True)
            return 0.5 * (tr_prior - logdet + tr_lin + w @ w)

        params = _lbfgs_minimise(phi, params, cfg)
        L = _tril_to_mat(params, d, idx)
        P = C @ L @ L.T @ C.T
        m_lin = mean_given_P(P, H, v)
        return (params, m_lin), None

    params0 = jnp.zeros(idx[0].shape[0])  # L = I  ->  P = P~ (Algorithm 1, line 2)
    (params, m_new), _ = jax.lax.scan(outer, (params0, m_pred), None, length=cfg.n_outer)
    L = _tril_to_mat(params, d, idx)
    P_new = _sym(C @ L @ L.T @ C.T)
    return m_new, P_new


def _diag_pos(d):
    """Positions of diagonal entries within the row-major tril_indices vector."""
    rows = jnp.arange(d)
    return rows * (rows + 1) // 2 + rows


def run_ekf_pro(f, h, Q, R, m0, P0, ys, cfg: ProConfig = ProConfig()) -> FilterResult:
    def step(carry, y):
        m, P = carry
        m_pred, P_pred = ekf_predict(f, Q, m, P)
        m, P = pro_update(h, R, m_pred, P_pred, y, cfg)
        return (m, P), (m, P, m_pred, P_pred)

    _, out = jax.lax.scan(step, (m0, P0), ys)
    return FilterResult(*out)
