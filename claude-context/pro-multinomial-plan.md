# Plan: combining PrO-KF with the Multinomial Kalman filter

Sources: `PrO-KF-paper.pdf` (Shen, Duran-Martin & Oates 2026; "PrO paper") and
`disturbance-paper.tex` (Multinomial EnKF draft; "MKF paper"). Code references are to
this repository (`prokf/`).

## 0. Summary

- **PrO-KF** handles *systematic misspecification*. It replaces the Bayesian update with
  one that minimises predictive loss, so a single Gaussian inflates its covariance whenever
  the data disagree with the model. Its weakness is that it has **no structure for discrete
  events**. A disturbance is treated as one more surprise, so the mean lags (Prop. 4: it
  moves no further than the KF's) and the inflated covariance comes from the dynamics, not
  from the disturbance. Unobserved states are therefore updated in the wrong direction.
- **MKF** handles *known discrete disturbances*. It carries a Gaussian mixture with one
  branch per disturbance history and reweights the branches by their predictive
  likelihood. Every branch, however, uses an ordinary Bayesian Kalman update. When the
  dynamics are misspecified in a way that is not a disturbance, the undisturbed branch
  becomes overconfident. The disturbed branch then becomes the only way to explain large
  residuals, which causes **false alarms**. The global τ grid and the slowly discounted bias
  term can absorb a *constant* misspecification but not an intermittent one.
- **Scenario:** a three-pool carbon model with only wood observed. The truth has two
  things the filters must cope with: (i) rare harvests, which the MKF models correctly,
  and (ii) multi-year drought regimes that cut productivity and raise wood mortality,
  which no filter models. These are run as a 2×2 design (disturbance on/off ×
  misspecification on/off), so each method's failure can be attributed to its cause.
- **Combination:** PrO-MKF. The PrO paper frames each filter update as an optimisation:
  minimise a loss plus KL to the forecast. Here the variational family is the MKF's
  labelled Gaussian mixtures and the loss is the PrO loss. With the Bayes loss the same
  objective gives the MKF analysis exactly; with one component it gives PrO-KF exactly.
  The component step is a *tempered* PrO-KF update, which is a one-parameter extension of
  `pro_update`. The weight step is a small convex problem on the simplex.

---

## 1. Scenario

### 1.1 Why this scenario

Each method needs a failure mode that the other method fixes:

| Feature of the truth | PrO-KF | MKF |
|---|---|---|
| Harvest: wood and leaf drop ~90% in one year, 25% of the removed carbon goes to soil, only wood observed | **Struggles.** A single Gaussian has no disturbance structure. Its covariance inflation follows the dynamics' cross-covariances, so leaf and soil are updated the wrong way (soil should *jump up*). The mean lags at the jump, and the predictive is unimodal ("no change" or "90% loss" cannot both be represented). | **Handles it.** The disturbed branch carries the joint leaf/wood/soil change. Its Kalman update moves the unobserved pools correctly, and the branch weight takes over in one step. |
| Drought regime: productivity ×0.4 and wood mortality ×2 for several years at a time; not in any filter's model | **Handles it.** Covariance is inflated in a data-driven way and the update stays conservative (PrO paper, Fig. 3 / Lorenz96). | **Struggles.** The undisturbed branch over-predicts wood year after year with a collapsed covariance (Bayesian update). One global τ either over-inflates the quiet years or under-inflates the droughts. The ρ = 0.9 bias term lags each regime switch and shifts only the observed entry. Repeated large negative residuals favour the harvest branch, so it raises **false alarms**, and a false harvest also resets the unobserved leaf and soil pools. |

The drought is deliberately *gradual but persistent*. It looks like a weak, slow
disturbance, so it is exactly where a filter whose only way of explaining a surprise is a
disturbance branch will misattribute it.

### 1.2 Model (annual step, VSEM-like toy)

State x = (C_l, C_w, C_s) in kg C m⁻². NPP depends on leaf carbon through light
interception:

```
NPP(x; N)   = N · (1 − exp(−c · C_l))
C_l'        = C_l + α · NPP − C_l / τ_l
C_w'        = C_w + (1 − α) · NPP − C_w / τ_w
C_s'        = C_s + C_l / τ_l + C_w / τ_w − C_s / τ_s
```

Starting values, to be checked in M1 so that the steady state is wood ≈ 15 and soil ≈ 20,
similar to the Oregon sites: N = 1.2, c = 3, α = 0.3, τ_l = 2, τ_w = 20, τ_s = 20. Process
noise is N(0, Q) with sd 0.1 on each pool. The model is nonlinear through NPP, so the EKF
linearisation matters.

**Truth (data-generating process):**
- *Drought regime* s_t ∈ {normal, drought}, a Markov chain with P(stay normal) = 0.95 and
  P(stay drought) = 0.8. That is a mean drought length of 5 years and about 20% of years
  in drought. In drought N → 0.4 N and τ_w → τ_w / 2 (drought mortality). Wood then
  declines by roughly 1 kg C m⁻² per year, about the observation sd per year, and the
  decline accumulates.
- *Harvest* z_t ~ Ber(p) with p = 0.03. It retains a fraction f ~ Beta(0.3, 2.7)
  (mean 0.1, sd 0.15) of leaf and wood, and moves 25% of the removed carbon to soil. This
  matches the MKF paper's harvest model, so the disturbance model is **well specified**
  for the MKF.
- *Observation:* wood only, y_t ~ N(C_w, 1.0²), so H = (0, 1, 0), as in the Oregon
  set-up.
- T = 100 years, starting from a spun-up steady state.

**Model assumed by all filters:** the normal regime always (no drought), the same Q and R.
The MKF and PrO-MKF also have the harvest branch with the true p and true Beta law.

### 1.3 The 2×2 design

| Cell | Harvests in truth | Droughts in truth | Purpose |
|---|---|---|---|
| A: well specified | no | no | Sanity check: all filters ≈ EKF |
| B: disturbance only | yes | no | Should show PrO-KF's failure |
| C: misspecification only | no | yes | Should show the MKF's failure (false alarms) |
| D: both | yes | yes | The target scenario |

The filters keep p = 0.03 in every cell, including the cells without harvests in the truth.

### 1.4 Secondary scenario (stress test, reuses existing code)

Lorenz96 from `prokf/lorenz96.py` with the existing switching-forcing misspecification,
plus a "blackout" disturbance. With probability 0.002 per step, a contiguous block of 10
components is multiplied by a random factor of about 0.1. This checks the combination in
d = 60 with nonlinear dynamics. Run it only after the carbon results are in.

---

## 2. Evaluation plan

### 2.1 Methods

| Name | Family | Update | Notes |
|---|---|---|---|
| EKF | 1 Gaussian | Bayes | `run_ekf` (exists) |
| PrO-EKF | 1 Gaussian | PrO | `run_ekf_pro` (exists) |
| MKF | 2-group mixture | Bayes | As in the MKF paper (Algorithm 3) with τ learned on a grid and bias correction on. EKF-linearised forecast moments instead of the ensemble/IS (the toy model is cheap and differentiable). Harvest moments are in closed form (§3.4). |
| MKF (τ known) | 2-group mixture | Bayes | Oracle reference, as in the MKF paper's Table 1 |
| PrO-MKF-B | 2-group mixture | PrO components, Bayes weights | First combination (§3.3) |
| PrO-MKF | 2-group mixture | Full PrO (§3.2) | Main proposal |

To check fidelity, run the MKF paper's ensemble-IS forecast as well (N = 200) on cell D
for 10 seeds, and confirm that the EKF-linearised MKF gives the same conclusions.

### 2.2 Protocol

- 100 seeds per cell, the same seeds for every method (common random numbers, so
  comparisons are paired).
- Settle any free scenario settings (drought severity, R) on **seeds 1000–1019** before
  looking at results, then report on seeds 0–99. No per-method tuning: PrO-KF has no
  hyperparameters; the MKF uses the MKF paper's τ grid and prior and ρ = 0.9.
- All runs in float64 under JAX, `jit` + `lax.scan` over time and `vmap` over seeds.

### 2.3 Metrics

Each metric is reported per cell, as the median and interquartile range over seeds, with
paired win rates against PrO-MKF.

1. **State accuracy:** RMSE of the analysis mean, per pool. Report the observed pool
   (wood) separately from the unobserved pools (leaf, soil), since the unobserved pools
   are where disturbance structure matters. Also split by time window: the 5 years after
   each harvest, drought years, and quiet years.
2. **Predictive performance (the PrO objective):** one-step-ahead log predictive density
   of y_t, CRPS, and PIT histograms with 50%/95% coverage. Report these separately in
   harvest years and drought years.
3. **Calibration of the state:** coverage of the 95% analysis interval for each pool.
   For mixtures, use quantiles of the mixture marginal, as in the MKF paper.
4. **Disturbance detection** (MKF variants): hit rate, defined as P(z_t = 1 | D_t) > 0.5 in
   a harvest year. Also report it *one year later*, because §3.2 predicts that PrO weights
   commit more slowly. False-alarm rate, **split into drought and non-drought years**; this
   is the key diagnostic of the MKF's failure mode.
5. **Learned process sd** (MKF): √E[1/τ | D_T] for each cell. This shows how much of the
   drought misspecification τ absorbs.
6. **Run time** per seed.

### 2.4 Figures

- An L_t trace like the PrO paper's Fig. 3 for one seed of cell D. Shade drought years,
  draw vertical lines at harvests, and add a panel below with P(z_t = 1) for each MKF
  variant.
- State traces for leaf, wood and soil with 95% bands around one harvest, one per method.
  This shows the unobserved-pool mechanism directly.
- Boxplots per cell × method of unobserved-pool RMSE and log predictive density.
- A detection / false-alarm table.

### 2.5 Expected outcomes (to confirm the scenario works)

| Cell | Expected |
|---|---|
| A | All methods similar; MKF false-alarm rate ≈ 0 |
| B | MKF ≫ PrO-EKF on leaf/soil RMSE after harvests and on log score in harvest years; PrO-EKF ≥ EKF |
| C | PrO-EKF ≫ MKF on log score and wood RMSE during droughts; MKF false alarms > 0 in drought years |
| D | Both degrade; PrO-MKF ≥ the better of the two on every metric group |

If B or C does not show the expected gap on the tuning seeds, adjust the scenario
(drought severity, R) on the tuning seeds only, and record the change.

---

## 3. Combined method: PrO-MKF

### 3.1 Starting point: the update as an optimisation problem

The PrO paper (eq. 4) writes every filter update as

    q_{k|k} = argmin_{q ∈ Q}  ℓ(y_k; q) + KL(q ‖ q_{k|k-1}).

The PrO-KF uses ℓ = ℓ^PrO = −log ∫ p(y|x) q(x) dx over Q = Gaussians. The MKF instead
keeps a **labelled mixture**. Write the forecast as a joint distribution over a component
label c = (j, k) (previous group j, disturbance type k) and the state x:

    q̃(c, x) = β̃_c · N(x; m̃_c, P̃_c),     β̃_c = γ_{t-1}^{(j)} · β_{k,t}.

Take the variational family to be labelled mixtures q(c, x) = w_c · N(x; m_c, P_c), and use
the joint KL (an upper bound on the KL between the marginals, which the label
bookkeeping keeps anyway):

    KL(q ‖ q̃) = KL(w ‖ β̃) + Σ_c w_c · KL(q_c ‖ q̃_c).

**Check (unification).** With the Bayes loss ℓ = −Σ_c w_c E_{q_c}[log p(y|x)], the
minimiser is q_c = the Kalman analysis of component c and w_c ∝ β̃_c ℓ_c(q̃_c). That is
exactly the MKF analysis (MKF paper, eqs. ell–Z, before projection). This is a test (§4).

### 3.2 PrO-MKF objective and algorithm

Use the PrO loss on the mixture's predictive:

    F(w, {q_c}) = −log Σ_c w_c ℓ_c(q_c)  +  KL(w ‖ β̃)  +  Σ_c w_c KL(q_c ‖ q̃_c),
    ℓ_c(q_c) = ∫ p(y|x) q_c(x) dx = N(y; H m_c, H P_c Hᵀ + R)   (after linearising h).

With one component this is exactly the PrO-KF objective (8). Minimise it by block
coordinate descent:

**Component step** (w fixed). Bound −log Σ w_c ℓ_c with responsibilities
r_c = w_c ℓ_c / Σ_c' w_c' ℓ_c' (EM / Jensen). Each component then solves

    q_c = argmin  −λ_c log ℓ_c(q_c) + KL(q_c ‖ q̃_c),     λ_c = r_c / w_c = ℓ_c / ℓ̄.

This is the **tempered** PrO-KF objective. Following the PrO paper's Props. 1–3:

- m*(P) = m̃ + P̃ Hᵀ (S(P)/λ + H P̃ Hᵀ)⁻¹ v
- Φ_λ(P) = ½ [ tr(P̃⁻¹P) − log|P| + vᵀ (S(P)/λ + H P̃ Hᵀ)⁻¹ v + λ log|S(P)| ]

The bracket is convex minus concave for any λ > 0, so the DoC + L-BFGS solver in
`pro_update` carries over with one extra argument (λ = 1 gives the current code). A
component that predicts y better than the mixture (λ > 1) is pulled harder towards the
data, and one that predicts worse stays close to its forecast. For a component that loses
its weight, staying close to its forecast is the right behaviour.

**Weight step** (q_c fixed). F is convex in w on the simplex: −log of a linear function,
plus a negative-entropy term, plus a linear term. Its stationarity condition is

    w_c ∝ β̃_c · exp( ℓ_c / ℓ̄  −  KL(q_c ‖ q̃_c) ).

Solve it with a few Newton or mirror-descent steps on 2(D+1) = 4 entries. Iterate the two
steps (typically 3–5 rounds), then apply the MKF's **projection** (moment matching within
the undisturbed and disturbed groups) unchanged.

**Property to watch.** Compare with the Bayes weights, w_c ∝ β̃_c ℓ_c. In the PrO weights
the likelihood enters through the *bounded* ratio ℓ_c/ℓ̄ ≤ 1/w_c, inside an exponential.
So one observation cannot push a low-prior branch to weight ≈ 1. Rough calculation: with
β̃_harvest = 0.03 and a harvest that only the harvest branch explains, the fixed point is
w ≈ 0.35. The next year the harvest group starts from about 0.35 and takes over. Expected
consequences:

- harvest detection is about one year slower than the MKF's;
- predictives are better calibrated in ambiguous years;
- far fewer false alarms in droughts.

This is the main hypothesis to test, and the reason for the hybrid below.

### 3.3 Hybrid PrO-MKF-B (first milestone)

Keep the MKF's Bayes weights, w_c ∝ β̃_c ℓ_c(q̃_c) evaluated at the *forecast* components,
and replace each component's Kalman analysis with `pro_update` (λ = 1). This is cheap and
uses only existing code. It has an indirect anti-false-alarm mechanism: during a drought,
the undisturbed branch's PrO-inflated covariance carries into next year's forecast, which
widens ℓ_0, so the undisturbed branch stays competitive with the harvest branch. Detection
stays as fast as the MKF's. It is not the optimum of a single objective, so treat it as an
ablation, not the method.

### 3.4 Other components

- **Branch forecast.** For each component (j, k), use an EKF prediction through the
  annual map (`ekf_predict`). A harvest is linear in x given the retained fraction f:
  x ↦ D(f) x + e_s · 0.25 · (1 − f)(C_l + C_w). So its mean and covariance follow in
  closed form from E[f] and Var[f] (law of total covariance, the same quantity the MKF
  paper's ensemble estimates).
- **τ learning and bias correction.** Both are optional in PrO-MKF, and off by default:
  PrO's covariance inflation targets the same misspecification and, unlike τ, adapts in
  time. Ablate them on vs off. Note that Σ_s log Z_s(τ) is already a prequential
  (predictive) score, so learning τ on a grid is compatible with the PrO view if it is kept.
- **Cost.** Per step: 4 components × (3–5 rounds) × a DoC solve in d = 3. This is
  negligible; the whole 2×2 × 100-seed study should run in minutes.

### 3.5 Risks

1. **The PrO weights may be too sticky** (§3.2), so a harvest is detected late and the
   unobserved pools lag for a year. Mitigation: compare against the hybrid (B). If the
   lag is costly, consider a PrO loss on the *group* predictive followed by Bayes weights
   within groups.
2. **The joint-KL bound** (labels kept) differs from the marginal-KL PrO objective, so the
   method is PrO relative to labelled mixtures. State this honestly in any write-up.
3. **Projection after PrO.** Moment matching already inflates covariance; check that
   the inflation is not counted twice (compare the PIT in cells A and B with the EKF and
   the MKF).
4. **Identifiability.** Drought and harvest are both wood losses. If the drought is too
   severe, *any* filter will confuse them. Calibrate severity on the tuning seeds so that
   a one-year drought loss stays below about 1.5 observation sd.

---

## 4. Implementation plan (this repo)

### 4.1 Files

| File | Contents |
|---|---|
| `prokf/carbon.py` | Toy carbon model, drought Markov chain, harvest, `simulate` (`lax.scan`, as in `lorenz96.py`), `assumed_model`, closed-form harvest moments |
| `prokf/filters.py` | Add `lam` (tempering) to `pro_update`; default 1.0 keeps current behaviour |
| `prokf/mixture.py` | `MixtureState` (weights, means, covs per group, optional τ grid), `branch_forecast`, `mkf_update` (Bayes), `pro_mkf_update` (§3.2), `pro_mkf_b_update` (§3.3), `project`, optional `bias_correction`; `run_*` wrappers with `lax.scan` |
| `prokf/metrics.py` | RMSE by window, log predictive density, CRPS and PIT for mixtures, interval coverage, detection / false-alarm |
| `run_carbon.py` | 2×2 × seeds × methods; saves `.npz` per cell |
| `plot_carbon.py` | The figures in §2.4 |
| `tests/test_mixture.py` | See below |

### 4.2 Tests (each one pins down a reduction or an identity)

1. A tempered `pro_update` with λ ≠ 1 matches brute-force minimisation of J_λ (extends
   `tests/test_pro_update.py`).
2. The MKF with p = 0 (one branch) equals the EKF, step by step.
3. PrO-MKF with one component equals `pro_update`.
4. Minimising the joint objective of §3.1 with the Bayes loss numerically gives the
   MKF's weights and components (the unification check).
5. The PrO-MKF weight step satisfies its stationarity condition, and F decreases at every
   block-coordinate round.
6. `project` preserves each group's total weight, mean and covariance.
7. The closed-form harvest moments match a Monte Carlo estimate (1e6 draws).

### 4.3 Milestones

| # | Deliverable | Gate before moving on |
|---|---|---|
| M1 | `carbon.py` + EKF/PrO-EKF on all 4 cells | Steady state ≈ target; drought and harvest visible in the traces; cell C shows PrO-EKF > EKF |
| M2 | MKF (Bayes) + metrics | Tests 2, 6, 7 pass; cell B shows MKF > PrO-EKF and cell C shows MKF false alarms (tuning seeds). **If not, revise the scenario here** |
| M3 | PrO-MKF-B (hybrid) | Test 3 passes; first full 2×2 table |
| M4 | Full PrO-MKF | Tests 1, 4, 5 pass; full table and figures |
| M5 | Ablations | τ learning on/off; bias correction on/off; wood-only vs wood+leaf observed; misspecified harvest severity (Beta mean 0.3 in truth) |
| M6 | Secondary Lorenz96 + blackout scenario | Same metric set at d = 60 |

### 4.4 Decisions to confirm before M1

- Wood-only observations (recommended: it is what makes disturbance structure matter, and
  it matches Oregon) or leaf + wood.
- The toy annual model, or porting VSEM itself (daily, PAR-driven) to JAX. Recommendation:
  the toy model first; port VSEM afterwards if the results are going into the MKF paper.
- Whether the MKF keeps τ learning and bias correction on in the main comparison.
  Recommendation: on, as published, with the τ-known oracle as a reference.
