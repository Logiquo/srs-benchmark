# Future-Lapse Monotonicity Elementary Quantile Score: Empirical Comparison and Unbiasedness Analysis

This document evaluates the impact of adding the **Future-Lapse Monotonicity (FLM)** upper bound to the Elementary Quantile Score $`S@\rho`$ (where $`\rho = \mathrm{DR} \in (0, 1)`$), comparing `moving_avg` against representative models from the FSRS family (`fsrs_v5`, `fsrs_v6`, `fsrs_v7`), and proves why FLM breaks mathematical unbiasedness and systematically favors conservative schedulers.

---

## 1. Score Comparison: With vs. Without FLM

### Setup

All results are computed on the 1,000-user `eval` split (180-day follow-up horizon, user-level macro-averaged ratio with 95% bootstrap confidence intervals):

- **Day-level (`day`):** 37,819,854 evaluated reviews (without same-day reviews).
- **Second-level (`sec`):** 53,773,113 evaluated reviews (with same-day reviews).

For `moving_avg`, which predicts a recall probability $`p_i`$ without a forgetting curve, we convert $`p_i`$ into a binary scheduling rule by thresholding against $`\rho`$:

$$
I_i(\rho) =
\begin{cases}
+\infty & \text{if } p_i \ge \rho, \\
0       & \text{if } p_i < \rho.
\end{cases}
$$

Under FLM, an interval $`I_i(\rho) \ge \Delta_{\mathrm{lapse}, i}`$ is marked as busted (receiving $`-\rho`$). For `moving_avg`, we report the finite-limit interpretation ($`I_i = M \to \infty`$ when $`p_i \ge \rho`$, so a review is busted if and only if the card has a finite subsequent lapse $`\Delta_{\mathrm{lapse}, i} < +\infty`$).

> [!NOTE]
> Under literal $`I_i = +\infty`$ with the condition $`I_i \ge \Delta_{\mathrm{lapse}, i}`$, even cards that never lapse ($`\Delta_{\mathrm{lapse}, i} = +\infty`$) satisfy $`+\infty \ge +\infty`$ and are busted, driving `moving_avg` down to `-5.5478 ± 0.1623` (`day` $`S@0.90`$), `-3.5140 ± 0.0446` (`day` $`S@0.80`$), `-5.7414 ± 0.1607` (`sec` $`S@0.90`$), and `-3.5485 ± 0.0418` (`sec` $`S@0.80`$).

### Day-Level (`day`) Results

| Algorithm | LogLoss ↓ | $`S@0.90`$ (No FLM) | $`S@0.90`$ (With FLM) | $`\Delta S@0.90`$ | $`S@0.80`$ (No FLM) | $`S@0.80`$ (With FLM) | $`\Delta S@0.80`$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `moving_avg` ($`\{0, +\infty\}`$) | **0.3394** | **+0.3208 ± 0.0182** | -0.5891 ± 0.0587 | -0.9099 | +0.5349 ± 0.0164 | -0.2066 ± 0.0468 | -0.7415 |
| `fsrs_v5` | 0.3728 | +0.2639 ± 0.0216 | +0.1435 ± 0.0248 | -0.1204 | +0.5182 ± 0.0167 | **+0.3617 ± 0.0184** | -0.1565 |
| `fsrs_v6` | 0.3573 | +0.2813 ± 0.0199 | **+0.1566 ± 0.0226** | -0.1247 | +0.5234 ± 0.0164 | +0.3152 ± 0.0200 | -0.2082 |
| `fsrs_v7` | 0.3453 | +0.3098 ± 0.0187 | +0.0656 ± 0.0265 | -0.2442 | **+0.5365 ± 0.0162** | +0.2181 ± 0.0239 | -0.3184 |

### Second-Level (`sec`) Results

| Algorithm | LogLoss ↓ | $`S@0.90`$ (No FLM) | $`S@0.90`$ (With FLM) | $`\Delta S@0.90`$ | $`S@0.80`$ (No FLM) | $`S@0.80`$ (With FLM) | $`\Delta S@0.80`$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `moving_avg` ($`\{0, +\infty\}`$) | 0.3305 | +0.3396 ± 0.0183 | -0.8233 ± 0.0608 | -1.1629 | +0.5519 ± 0.0164 | -0.3834 ± 0.0489 | -0.9353 |
| `fsrs_v5` | 0.4939 | +0.1735 ± 0.0268 | -0.0292 ± 0.0305 | -0.2027 | +0.5012 ± 0.0187 | **+0.3086 ± 0.0209** | -0.1926 |
| `fsrs_v6` | 0.4064 | +0.2508 ± 0.0222 | +0.0737 ± 0.0261 | -0.1771 | +0.5024 ± 0.0176 | +0.2758 ± 0.0208 | -0.2266 |
| `fsrs_v7` | **0.3234** | **+0.3735 ± 0.0175** | **+0.1005 ± 0.0250** | -0.2730 | **+0.5778 ± 0.0146** | +0.2247 ± 0.0223 | -0.3531 |

### Key Observations

1. **Why FLM was introduced:** Without FLM, `moving_avg` using trivial $`\{0, +\infty\}`$ thresholding beats `fsrs_v5`, `fsrs_v6`, and `fsrs_v7` on `day` $`S@0.90`$ (`+0.3208` vs. `+0.3098` for `fsrs_v7`) and beats `fsrs_v5` and `fsrs_v6` in every column. Enabling FLM eliminates this exploit, collapsing `moving_avg` to strongly negative scores (`-0.5891` / `-0.8233` at $`S@0.90`$).
2. **Unintended side effect — ranking inversion among FSRS models:** Without FLM, the FSRS generations rank in exact agreement with probabilistic accuracy (`fsrs_v7 > fsrs_v6 > fsrs_v5`). Once FLM is turned on, `fsrs_v7` suffers roughly **twice the penalty** of `fsrs_v5` (`-0.2442` vs. `-0.1204` on `day` $`S@0.90`$; `-0.3184` vs. `-0.1565` on `day` $`S@0.80`$), causing the ranking to invert:
   - `day` $`S@0.90`$: `fsrs_v6` (`+0.1566`) > `fsrs_v5` (`+0.1435`) > `fsrs_v7` (`+0.0656`)
   - `day` $`S@0.80`$: `fsrs_v5` (`+0.3617`) > `fsrs_v6` (`+0.3152`) > `fsrs_v7` (`+0.2181`)
   - `sec` $`S@0.80`$: `fsrs_v5` (`+0.3086`, LogLoss `0.4939`) > `fsrs_v6` (`+0.2758`) > `fsrs_v7` (`+0.2247`, LogLoss `0.3234`)

---

## 2. Why FLM Breaks Mathematical Unbiasedness and Favors Conservative Schedulers

### 2.1 Pure Elementary Quantile Score Is Strictly Proper (Unbiased)

Fix a review $`i`$ and condition on the card's history up to the previous review. Let $`R_i^{\star}(t) = \Pr(Y_i = 1 \mid \Delta_i = t)`$ be the card's true strictly decreasing forgetting curve, and let $`I_i^{\star}(\rho) := (R_i^{\star})^{-1}(\rho)`$ be the true $`\rho`$-quantile review interval.

Under the original Elementary Quantile Score, for any proposed interval $`I_i`$:

$$
\mathbb{E}\big[s_i(I_i, \rho) \mid \Delta_i = t\big] =
\begin{cases}
R_i^{\star}(t)(1 - \rho) - \big(1 - R_i^{\star}(t)\big)\rho = R_i^{\star}(t) - \rho & \text{if } t \le I_i, \\
0 & \text{if } t > I_i.
\end{cases}
$$

Taking expectation over the logged elapsed time $`\Delta_i \sim f_{\Delta_i}(t)`$:

$$
\mathbb{E}\big[s_i(I_i, \rho)\big] = \int_{0}^{I_i} \big(R_i^{\star}(t) - \rho\big)\, f_{\Delta_i}(t)\, dt.
$$

Differentiating with respect to $`I_i`$:

$$
\frac{\partial}{\partial I_i}\,\mathbb{E}\big[s_i(I_i, \rho)\big] = \big(R_i^{\star}(I_i) - \rho\big)\, f_{\Delta_i}(I_i).
$$

Because $`R_i^{\star}(t) > \rho`$ for $`t < I_i^{\star}(\rho)`$ and $`R_i^{\star}(t) < \rho`$ for $`t > I_i^{\star}(\rho)`$, the expected score is **uniquely maximized at the true interval** $`I_i = I_i^{\star}(\rho)`$ (for any logging distribution with $`f_{\Delta_i} > 0`$). Thus pure $`S@\rho`$ is mathematically unbiased (strictly proper) for $`I_i^{\star}(\rho)`$.

### 2.2 FLM Adds a Monotone Penalty That Shifts the Optimum Downward

Now replace $`s_i`$ with $`s_i^{\mathrm{FLM}}`$. When $`t \le I_i`$ and the card is recalled at review $`i`$ ($`Y_i = 1`$), FLM flips the reward from $`+(1 - \rho)`$ to $`-\rho`$ (a loss of $`(1 - \rho) - (-\rho) = 1`$) whenever a subsequent lapse occurs at cumulative time $`\Delta_{\mathrm{lapse}, i} \le I_i`$.

Define the conditional future-lapse CDF given recall at elapsed time $`t`$:

$$
q_i(I_i \mid t) := \Pr\big(\Delta_{\mathrm{lapse}, i} \le I_i \;\big|\; Y_i = 1, \Delta_i = t\big).
$$

Note that $`q_i(I_i \mid t) = 0`$ for $`I_i \le t`$ and is **monotonically non-decreasing** in $`I_i`$ on $`[t, \infty)`$, with non-negative density $`q_i'(I_i \mid t) = \frac{\partial}{\partial I_i} q_i(I_i \mid t) \ge 0`$.

For $`t \le I_i`$, the conditional expected FLM score is:

$$
\mathbb{E}\big[s_i^{\mathrm{FLM}}(I_i, \rho) \mid \Delta_i = t\big] = \big(R_i^{\star}(t) - \rho\big) - R_i^{\star}(t)\, q_i(I_i \mid t).
$$

Integrating over $`\Delta_i \sim f_{\Delta_i}(t)`$:

$$
\mathbb{E}\big[s_i^{\mathrm{FLM}}(I_i, \rho)\big] = \underbrace{\int_{0}^{I_i} \big(R_i^{\star}(t) - \rho\big)\, f_{\Delta_i}(t)\, dt}_{\text{unbiased pure EQS}} - \underbrace{\int_{0}^{I_i} R_i^{\star}(t)\, q_i(I_i \mid t)\, f_{\Delta_i}(t)\, dt}_{\text{FLM penalty } \ge 0}.
$$

Applying the Leibniz integral rule (and using $`q_i(I_i \mid I_i) = 0`$ since any subsequent lapse after a recall at $`t = I_i`$ occurs strictly after $`I_i`$):

$$
\frac{\partial}{\partial I_i}\,\mathbb{E}\big[s_i^{\mathrm{FLM}}(I_i, \rho)\big] = \big(R_i^{\star}(I_i) - \rho\big)\, f_{\Delta_i}(I_i) - \int_{0}^{I_i} R_i^{\star}(t)\, q_i'(I_i \mid t)\, f_{\Delta_i}(t)\, dt.
$$

Now evaluate this derivative at the **true** optimal interval $`I_i = I_i^{\star}(\rho)`$, where $`R_i^{\star}(I_i^{\star}(\rho)) = \rho`$:

$$
\left.\frac{\partial}{\partial I_i}\,\mathbb{E}\big[s_i^{\mathrm{FLM}}(I_i, \rho)\big]\right|_{I_i = I_i^{\star}(\rho)} = -\int_{0}^{I_i^{\star}(\rho)} R_i^{\star}(t)\, q_i'(I_i^{\star}(\rho) \mid t)\, f_{\Delta_i}(t)\, dt < 0
$$

whenever there is positive probability of a future lapse around $`I_i^{\star}(\rho)`$.

### 2.3 Consequence: Systematic Bias Toward Conservative Schedulers

Because the expected FLM score has a **strictly negative slope** at the true interval $`I_i^{\star}(\rho)`$, the Bayes-optimal interval under FLM satisfies:

$$
I_i^{\mathrm{FLM}\star}(\rho) < I_i^{\star}(\rho).
$$

This reveals three structural flaws of FLM:

1. **Loss of properness:** Even an oracle that knows the exact true forgetting curve $`R_i^{\star}(t)`$ is **penalized** for reporting the true interval $`I_i^{\star}(\rho)`$ and can strictly improve its FLM $`S@\rho`$ score by artificially shrinking its intervals.
2. **Asymmetric risk against long intervals:** Lengthening $`I_i`$ near $`I_i^{\star}(\rho)`$ yields zero first-order gain on newly covered reviews (since $`R_i^{\star}(I_i^{\star}) - \rho = 0`$), while simultaneously increasing the probability of triggering a full $`-1`$ swing (from $`+(1 - \rho)`$ to $`-\rho`$) on *all* earlier recalled reviews $`\Delta_i < I_i`$ whose cards eventually lapse.
3. **Systematic preference for conservative schedulers:** Schedulers that systematically **under-predict** stability or clip/dampen long intervals (such as `fsrs_v5` and `fsrs_v6` compared to `fsrs_v7`) avoid future-lapse busts and earn artificially inflated FLM $`S@\rho`$ scores—even when their probability calibration (LogLoss) and discrimination (AUC) are substantially worse. Conversely, better-calibrated schedulers that accurately schedule longer intervals for well-learned cards are disproportionately penalized.
