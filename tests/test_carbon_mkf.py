"""Checks for the carbon scenario, the simplified Multinomial EnKF and the mixture scores."""
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from prokf.carbon import CarbonParams, Scenario, simulate, steady_state  # noqa: E402
from prokf.filters import ekf_update, run_ekf  # noqa: E402
from prokf.metrics import mix_crps  # noqa: E402
from prokf.mkf import kalman_analysis, run_mkf  # noqa: E402


def test_kalman_analysis_matches_ekf_update():
    k1, k2 = jax.random.split(jax.random.PRNGKey(1))
    A = jax.random.normal(k1, (3, 3))
    C = A @ A.T + jnp.eye(3)
    m = jnp.array([0.5, 10.0, 20.0])
    H = jnp.array([[0.0, 1.0, 0.0]])
    R = jnp.eye(1)
    y = jnp.array([7.0])
    mu, Sig, _ = kalman_analysis(m, C, H, R, y)
    mu2, Sig2 = ekf_update(lambda x: H @ x, R, m, C, y)
    assert jnp.allclose(mu, mu2) and jnp.allclose(Sig, Sig2)


def test_mkf_without_disturbance_matches_kf_on_linear_model():
    """p = 0 (all weight on the undisturbed branch), linear dynamics, big ensemble -> KF."""
    A = jnp.array([[0.9, 0.0, 0.0], [0.1, 0.95, 0.0], [0.05, 0.05, 0.9]])
    f = lambda x: A @ x
    Q = jnp.diag(jnp.array([0.05, 0.1, 0.1]) ** 2)
    H = jnp.array([[0.0, 1.0, 0.0]])
    R = jnp.eye(1)
    m0, P0 = jnp.array([1.0, 10.0, 5.0]), jnp.eye(3)
    ys = jnp.linspace(10, 5, 20)[:, None]
    kf = run_ekf(f, lambda x: H @ x, Q, R, m0, P0, ys)
    mk = run_mkf(jax.random.PRNGKey(0), f, lambda k, x: x, Q, H, R, m0, P0, ys, 0.0, n_ens=200_000)
    assert jnp.allclose(mk.weights[:, 0], 1.0)
    assert jnp.allclose(mk.means[:, 0], kf.means, atol=0.05)
    assert jnp.allclose(mk.covs[:, 0], kf.covs, atol=0.02)


def test_mixture_crps_matches_monte_carlo():
    w, m, s = jnp.array([0.7, 0.3]), jnp.array([0.0, 4.0]), jnp.array([1.0, 0.5])
    y = 1.3
    key = jax.random.PRNGKey(2)
    n = 400_000
    k1, k2, k3, k4 = jax.random.split(key, 4)
    c1 = jax.random.choice(k1, 2, (n,), p=w)
    c2 = jax.random.choice(k2, 2, (n,), p=w)
    X1 = m[c1] + s[c1] * jax.random.normal(k3, (n,))
    X2 = m[c2] + s[c2] * jax.random.normal(k4, (n,))
    mc = jnp.mean(jnp.abs(X1 - y)) - 0.5 * jnp.mean(jnp.abs(X1 - X2))
    assert abs(mix_crps(w, m, s, y) - mc) < 0.01


def test_scenario_switches():
    prm = CarbonParams()
    xs = steady_state(prm)
    key = jax.random.PRNGKey(3)
    off = simulate(key, prm, Scenario(harvests=False, droughts=False, n_years=2000), xs)
    assert not off["harvest"].any() and not off["drought"].any()
    on = simulate(key, prm, Scenario(n_years=20_000), xs)
    # stationary drought fraction = (1 - 0.95) / ((1 - 0.95) + (1 - 0.8)) = 0.2
    assert abs(float(on["drought"].mean()) - 0.2) < 0.02
    assert abs(float(on["harvest"].mean()) - 0.03) < 0.005
    assert np.all(np.asarray(on["x"]) > 0)
