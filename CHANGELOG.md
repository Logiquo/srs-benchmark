# Changelog

## 2026-11-26 — Elementary Quantile Score

Introduced the **Elementary Quantile Score** (Ehm, Gneiting, Jordan, & Krüger, 2016, *"Of Quantiles and Expectiles: Consistent Scoring Functions, Choquet Representations and Forecast Rankings"*, *JRSS-B*, 78(3), 505–562) as the scheduling evaluation metric for spaced repetition schedulers.

Let $`\rho = \mathrm{DR} \in (0, 1)`$ denote the target Desired Retention, $`\Delta_i > 0`$ the actual elapsed time before review $`i`$, $`y_i \in \{0, 1\}`$ the observed recall outcome ($`1`$ = recall, $`0`$ = lapse), and $`I_i(\rho)`$ the scheduler's predicted interval for target retention $`\rho`$. The per-review raw score and normalized skill score $`S@\rho`$ are:

$$
s_i(I_i, \rho) = \mathbf{1}[\Delta_i \le I_i(\rho)] \cdot \big(y_i - \rho\big) =
\begin{cases}
1 - \rho & \text{if } \Delta_i \le I_i(\rho) \text{ and } y_i = 1, \\
-\rho    & \text{if } \Delta_i \le I_i(\rho) \text{ and } y_i = 0, \\
0        & \text{if } \Delta_i > I_i(\rho),
\end{cases}
$$

$$
S@\rho = \frac{\sum_{i=1}^{N} s_i(I_i, \rho)}{\sum_{i=1}^{N} (1 - \rho)\, y_i}.
$$

**Why this metric:** Unlike LogLoss or AUC—which only evaluate predicted recall probability at the logged review time—$`S@\rho`$ directly scores the **scheduled interval** $`I_i(\rho)`$ using only observed binary review logs, without requiring any parametric assumption about the true forgetting curve. It is a strictly proper scoring rule for the $`\rho`$-quantile review interval, achieves $`S@\rho = 1`$ for all $`\rho \in (0, 1)`$ if and only if $`\mathrm{LogLoss} = 0`$, and integrates over $`\rho \in (0, 1)`$ to recover MSE (Brier Score) and LogLoss.

See [000_Elementary Quantile Score.md](docs/000_Elementary%20Quantile%20Score.md) for the mathematical proofs.

---

## 2026-11-27 — Future-Lapse Monotonicity Elementary Quantile Score (FLM-EQS)

Extended the Elementary Quantile Score with the **Future-Lapse Monotonicity (FLM)** upper bound.

**What Future-Lapse Monotonicity is:** Under the assumption that additional successful reviews cannot shorten a memory's latent lifespan, if a card later lapses at cumulative elapsed time $`\Delta_{\mathrm{lapse}, i}`$ from the prior review (with $`\Delta_{\mathrm{lapse}, i} = +\infty`$ if no subsequent lapse occurs), then its latent forgetting time at review $`i`$ satisfies $`T_i^{\star} \le \Delta_{\mathrm{lapse}, i}`$. Whenever a scheduler proposes an interval $`I_i(\rho) \ge \Delta_{\mathrm{lapse}, i}`$, that interval is proven too long and receives the lapse penalty $`-\rho`$ instead of the recall reward $`1 - \rho`$:

$$
s_i^{\mathrm{FLM}}(I_i, \rho) = \mathbf{1}[\Delta_i \le I_i(\rho)] \cdot \Big[ -\rho\,\mathbf{1}\big[I_i(\rho) \ge \Delta_{\mathrm{lapse}, i}\big] + (1 - \rho)\,\mathbf{1}\big[y_i = 1 \;\land\; I_i(\rho) < \Delta_{\mathrm{lapse}, i}\big] \Big].
$$

**Why we added FLM:** Under the original Elementary Quantile Score, a trivial non-scheduling baseline (`moving_avg`) that ignores elapsed time and simply outputs binary intervals $`I_i(\rho) \in \{0, +\infty\}`$ by thresholding its predicted recall probability $`R`$ against $`\rho`$ ($`I_i = +\infty`$ if $`R \ge \rho`$, else $`0`$) outperforms most real spaced repetition schedulers—including FSRS-5, FSRS-6, and FSRS-7 on day-level $`S@0.90`$. Adding FLM penalizes such $`+\infty`$ interval explosions using subsequent lapses in the card's history.

See [001_Future-Lapse Monotonicity Elementary Quantile Score.md](docs/001_Future-Lapse%20Monotonicity%20Elementary%20Quantile%20Score.md) for the empirical comparison with/without FLM and an analysis of how FLM breaks unbiasedness and biases evaluation toward conservative schedulers.

---

## 2026-11-29 — Inverse Propensity Scoring Elementary Quantile Score (IPS-EQS)

Replaced FLM-EQS with Inverse Propensity Scoring Elementary Quantile Score (IPS-EQS) to restore unbiased evaluation of spaced repetition schedulers.

**Why we moved beyond FLM-EQS:** The `echo` baseline—which ignores forgetting curves and simply scales a moving-average prediction of the next review interval—breaks FLM-EQS by avoiding $`+\infty`$ interval explosions. More fundamentally, FLM-EQS is a biased estimator: penalizing earlier recalled reviews using future lapses systematically shifts the optimal interval downward and favors overly conservative schedulers over better-calibrated ones.

**How IPS-EQS fixes this:** IPS-EQS keeps the original Elementary Quantile Score unbiased by reweighting each observed review with the clipped inverse propensity of its actual elapsed time $`\Delta_i`$ relative to a log-uniform target distribution, estimated by a learned propensity model. Standard results from inverse propensity scoring show that as long as the propensity model is blind to the actual recall/lapse outcome $`y_i`$ during training and only predicts the scheduling (elapsed-time) distribution, IPS-EQS preserves strict properness (even under weight clipping) and correctly distinguishes stronger memory models from weaker ones. To guard against propensity-model misspecification, we also train multiple independent propensity models to cross-validate our rankings, verified via Probability Integral Transform (PIT) and Effective Sample Size (ESS) diagnostics.

See [002_Inverse Propensity Scoring Elementary Quantile Score.md](docs/002_Inverse%20Propensity%20Scoring%20Elementary%20Quantile%20Score.md) for the intuitive explanation, mathematical proofs, and propensity-model diagnostic table.

---

## 2026-11-29 — Propensity Model Ensemble (Validation-NLL Linear Density Stacking)

Added density-level **Validation-NLL Linear Mixture Stacking** (`srs-propensity ensemble`) to aggregate multiple independent propensity models (`resmlp_hist`, `mdn`, `lgbm_hist`) into a single unified IPS-EQS leaderboard.

**Why density-level stacking instead of post-hoc score/rank averaging:** Given $`K`$ outcome-blind propensity models $`\hat{f}_i^{(1)}, \dots, \hat{f}_i^{(K)}`$, fitting convex mixture weights $`\alpha^{\star} \in \Delta^{K-1}`$ strictly on the disjoint validation split (`pretrain_500_50_val`) to minimize negative log-likelihood:

$$
\hat{f}_i^{\mathrm{ens}}(t) = \sum_{m=1}^{K} \alpha_m^{\star} \hat{f}_i^{(m)}(t), \qquad
w_i^{\mathrm{ens}}(t) = \min\!\left(\frac{\pi(t)}{\hat{f}_i^{\mathrm{ens}}(t)},\; M\right)
$$

preserves normalization, closed-form CDF/PIT, causality, and strict properness of IPS-EQS under misspecification and clipping, while provably lowering KL divergence ($`D_{\mathrm{KL}}(f^{\star} \| \hat{f}^{\mathrm{ens}}) \le \min_m D_{\mathrm{KL}}(f^{\star} \| \hat{f}^{(m)})`$) and acting as **defensive importance sampling** (weighted harmonic mean of importance weights, suppressing single-model tail blind spots and second-moment variance).

**Empirical verification on 1,000 `eval` users:** All three architectures naturally receive positive stacking weight (`day`: `0.1590 / 0.8073 / 0.0337`, `sec`: `0.2568 / 0.6404 / 0.1027`), strictly beating every single propensity model in out-of-sample NLL (`day`: `2.1365` vs `2.1500`, `sec`: `0.3153` vs `0.3503`) while reducing tail clip rate below every constituent model (`day`: `0.36%`, `sec`: `0.41%`).

See [003_Propensity Model Ensemble.md](docs/003_Propensity%20Model%20Ensemble.md) for the full mathematical proofs, CLI usage, and 1,000-user diagnostic comparison.
