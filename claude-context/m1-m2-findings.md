# M1 + M2 findings: EKF, PrO-EKF and the simplified Multinomial EnKF on the carbon scenario

Follows `pro-multinomial-plan.md`. Settings used here:
- wood-only observations;
- the toy annual model;
- process error Q known to every filter (no τ learning, no bias correction);
- the MKF is the simplified Multinomial EnKF of `disturb-multi-enkf.tex`, with J = 200
  members resampled from the previous mixture each year. Half get process noise
  (undisturbed), half get a harvest; one Gaussian is fitted per half; weights are
  π_k · N(y; H m_k, S_k).

Code: `prokf/carbon.py`, `prokf/mkf.py`, `prokf/metrics.py`, `run_carbon.py`,
`plot_carbon.py`. Results (seeds 0–99, 100 years each):
- `figures/carbon/drought/`: the scenario as planned, with the misspecified regime
  NPP ×0.4 and wood residence ×0.5;
- `figures/carbon/boom/`: the variant with NPP ×2 and wood residence ×2.

Each folder has `summary.md`, `win_rates.md`, `boxplots.png` and `showcase_D.png`. The
scenario was settled on tuning seeds 1000–1019 before seeds 0–99 were run.

## Headline numbers (median over seeds, all years)

| Cell | Metric | EKF | PrO-EKF | MKF |
|---|---|---|---|---|
| A well specified | log pred. y | −1.48 | −1.48 | −1.50 |
| B harvests only | log pred. y | −9.03 | −3.24 | **−1.65** |
| B harvests only | RMSE soil (post-harvest) | 2.70 | 8.09 | **0.52** |
| C drought only | log pred. y (drought years) | −8.53 | −3.40 | **−3.35** |
| C drought only | RMSE wood (drought years) | 3.57 | 1.92 | **1.71** |
| C **boom** only | log pred. y (boom years) | −13.78 | **−4.14** | −10.98 |
| C **boom** only | RMSE wood (boom years) | 4.77 | **2.54** | 4.11 |
| D harvests + drought | log pred. y | −9.72 | −3.07 | **−1.91** |
| D harvests + **boom** | log pred. y, post-harvest / boom years | −45.1 / −9.19 | −13.8 / **−3.57** | **−2.44** / −7.09 |

Paired win rates for cell D with boom, over 100 seeds: PrO-EKF has the better log score in
**99%** of seeds in boom years; the MKF in **99%** of seeds in post-harvest years.

## Findings

1. **Cell B works as planned.** PrO-EKF cannot handle harvests: post-harvest wood RMSE
   6.0 vs 0.6 for the MKF. Its log score is far better than the EKF's (−3.2 vs −9.0)
   because the covariance inflation stops the predictive collapsing, but the MKF is far
   ahead of both. The MKF detects 73% of harvests in the harvest year. The misses are
   mostly mild harvests (large retained fraction). Its false-alarm rate in quiet years
   is 0.1%.

2. **Downward misspecification (drought) does not break the MKF.** In cell C with
   drought, the MKF matches or beats PrO-EKF: log score −3.35 vs −3.40 in drought years
   (PrO wins only 44% of seeds), and wood RMSE 1.71 vs 1.92. The reason is a mechanism
   in the simplified MKF. Each year's ensemble is resampled from the *whole* mixture, so
   even a few percent of weight on the harvest component spreads members towards low
   wood. The undisturbed component's sample covariance is then inflated. **The harvest
   branch acts as one-sided covariance inflation.** It absorbs exactly the residuals a
   drought produces, at the cost of more false alarms: 5.2% of drought years vs 0.3% of
   normal years. In cell D with drought the MKF wins outright (log score −1.91 vs −3.07),
   so the planned scenario does not create the trade-off we need.

3. **Upward misspecification (boom) gives the intended trade-off.** The harvest branch
   cannot explain wood growing faster than the model predicts, so the MKF's undisturbed
   component is overconfident, much like the EKF. In boom years PrO-EKF has a log score
   of −4.1 vs −11.0 for the MKF, and wins on wood RMSE. In cell D with boom, **each
   method wins its own regime in 99% of seeds**, and they are about tied overall
   (−3.79 vs −3.26). This is the gap a combined method should close.

4. **New problem: PrO-EKF corrupts the unobserved pools.** Soil RMSE for PrO-EKF is 4–10
   whenever there is any misspecification or disturbance, against 0.5–2 for the EKF and
   the MKF. In the showcase seed its soil estimate goes negative. The soil 95% interval
   covers the truth in only 8–40% of years, so it is wrong *and* overconfident. Leaf is
   never updated at all.
   - **Mechanism.** With only wood observed, the PrO objective inflates P_ww. The
     cheapest way to do that under the KL penalty keeps soil-given-wood fixed, so it
     inflates along the prior's wood–soil regression. The wood–soil correlation rises
     from 0.35 (EKF) to 0.9–0.98, and each subsequent wood residual drags soil with it
     through m* = m̃ + P̃Hᵀ(…)⁻¹v.
   - **Not a solver issue:** 3×50 and 20×500 DoC/L-BFGS iterations give identical
     results.
   - **Why it matters:** the PrO loss only scores predictions of y, so nothing in the
     objective protects unobserved states. The paper's experiments observe every state
     (Lorenz96: H = I) or the position directly, so this did not show up there.

5. **The MKF's harvest branch is a general escape valve.** In boom years the MKF sometimes
   calls a "harvest" with P ≈ 1 to explain an *upward* jump in wood (showcase, year 48).
   The harvest component's forecast covariance is very wide (the retained fraction has
   sd 0.15), so it wins the likelihood comparison for any large surprise in either
   direction. Its Kalman update then moves wood up to the data and resets leaf.

6. **Metric caveat.** "y PIT inside the central 95%" is degenerate for the MKF. With
   π_harvest = 0.03 > 0.025, the lower 2.5% quantile always lies inside the harvest
   component, so low observations are always "covered". Use the log score and CRPS for
   the MKF.

## Do we need another scenario?

**Yes. Replace the drought regime with the boom regime, or with a two-sided regime.**

- **The planned (drought) scenario fails the M2 gate.** Cell C does not show the MKF
  failing, because the harvest branch already inflates the forecast for any *downward*
  surprise. Cell D is then won outright by the MKF, so a combination has nothing to add.
- **Recommended:** keep everything else and use a two-sided misspecification. A
  three-state regime chain (normal / drought / boom) is closest to reality. Alternatively,
  use boom only, which is the cleanest test. The boom runs already pass the gate: each
  method wins its own regime in 99% of seeds.
- **Separately, the plan should address finding 4 before M3.** A PrO-MKF built from
  `pro_update` components will inherit the soil corruption in the undisturbed branch.
  Options to evaluate in M3:
  1. a PrO update restricted to the observed block, keeping the Kalman conditional
     update for the unobserved states;
  2. a structural constraint on P, e.g. inflate only Q or P̃ by a scalar (the PrO
     objective then becomes a one-dimensional problem);
  3. report unobserved-state calibration as a first-class metric, so that the combination
     is not judged on log predictive density alone.
