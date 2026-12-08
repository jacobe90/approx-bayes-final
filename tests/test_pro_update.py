"""Sanity checks for the EKF-PrO update against direct minimisation of (10)."""
import jax
import jax.numpy as jnp
import optax

jax.config.update("jax_enable_x64", True)

from prokf.filters import ProConfig, ekf_update, pro_update  # noqa: E402


def J(m, P, m_pred, P_pred, H, R, y):
    """Objective (10), up to an additive constant."""
    S = H @ P @ H.T + R
    Pi = jnp.linalg.inv(P_pred)
    r = y - H @ m
    return 0.5 * (jnp.trace(Pi @ P) + (m - m_pred) @ Pi @ (m - m_pred)
                  + jnp.linalg.slogdet(S)[1] - jnp.linalg.slogdet(P)[1]
                  + r @ jnp.linalg.solve(S, r))


def brute_force(m_pred, P_pred, H, R, y, iters=3000):
    d = m_pred.shape[0]
    idx = jnp.tril_indices(d)

    def unpack(p):
        m = p[:d]
        L = jnp.zeros((d, d)).at[idx].set(p[d:])
        L = L - jnp.diag(jnp.diag(L)) + jnp.diag(jnp.exp(jnp.diag(L)))
        return m, L @ L.T

    loss = lambda p: J(*unpack(p), m_pred, P_pred, H, R, y)
    Lp = jnp.linalg.cholesky(P_pred)
    Lp = Lp - jnp.diag(jnp.diag(Lp)) + jnp.diag(jnp.log(jnp.diag(Lp)))
    p = jnp.concatenate([m_pred, Lp[idx]])
    opt = optax.lbfgs()
    st = opt.init(p)
    vg = optax.value_and_grad_from_state(loss)
    def step(carry, _):
        p, st = carry
        v, g = vg(p, state=st)
        u, st = opt.update(g, st, p, value=v, grad=g, value_fn=loss)
        return (optax.apply_updates(p, u), st), None

    (p, _), _ = jax.jit(lambda c: jax.lax.scan(step, c, None, length=iters))((p, st))
    return unpack(p), loss(p)


def test_matches_brute_force_and_inflates():
    key = jax.random.PRNGKey(0)
    d, k = 4, 3
    k1, k2, k3, k4 = jax.random.split(key, 4)
    A = jax.random.normal(k1, (d, d))
    P_pred = A @ A.T + 0.5 * jnp.eye(d)
    m_pred = jax.random.normal(k2, (d,))
    Hm = jax.random.normal(k3, (k, d))
    R = 0.5 * jnp.eye(k)
    y = Hm @ m_pred + 4.0 * jax.random.normal(k4, (k,))  # surprising datum
    h = lambda x: Hm @ x

    cfg = ProConfig(n_outer=30, n_inner=200, gtol=1e-9)
    m_pro, P_pro = jax.jit(lambda mp, Pp, yy: pro_update(h, R, mp, Pp, yy, cfg))(m_pred, P_pred, y)
    (m_bf, P_bf), J_bf = brute_force(m_pred, P_pred, Hm, R, y)
    J_pro = J(m_pro, P_pro, m_pred, P_pred, Hm, R, y)
    print("J PrO", J_pro, "J brute force", J_bf)
    assert J_pro <= J_bf + 1e-6
    assert jnp.allclose(m_pro, m_bf, atol=1e-3)
    assert jnp.allclose(P_pro, P_bf, atol=1e-3)

    # Proposition 4: mean moves no further than KF's, and covariance is inflated
    m_kf, P_kf = ekf_update(h, R, m_pred, P_pred, y)
    assert jnp.linalg.norm(m_pro - m_pred) <= jnp.linalg.norm(m_kf - m_pred) + 1e-9
    assert jnp.trace(P_pro) >= jnp.trace(P_kf)


if __name__ == "__main__":
    test_matches_brute_force_and_inflates()
    print("ok")
