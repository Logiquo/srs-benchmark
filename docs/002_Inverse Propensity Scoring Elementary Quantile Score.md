# Inverse Propensity Scoring Elementary Quantile Score (IPS-EQS)

This document explains IPS-EQS—a strictly proper importance-weighted extension of the Elementary Quantile Score (`000`) that is unbiased for the target evaluation density under exact unclipped propensities, retains strict properness under propensity misspecification and weight clipping, and fixes both the `moving_avg` / `echo` exploits and the conservative bias of FLM-EQS (`001`). It is written for readers with a general math and computer science background, without assuming formal training in statistics.

---

## 1. Why Pure EQS and FLM-EQS Are Not Enough

In [000_Elementary Quantile Score.md](000_Elementary%20Quantile%20Score.md), we showed that the raw Elementary Quantile Score:

$$
s_i(I_i, \rho) = \mathbf{1}[\Delta_i \le I_i(\rho)] \cdot (y_i - \rho)
$$

is strictly proper: if we average over the true distribution, the uniquely best interval a scheduler can output is the true $`\rho`$-quantile interval $`I_i^{\star}(\rho)`$.

So why did trivial baselines still beat real schedulers in practice?

1. **Observational bias in review logs:** Real review logs are not collected at random times. Regardless of whether a card's memory lasts days or months, the user's historical scheduler (e.g., Anki / SM-2 / FSRS) deliberately schedules each review right around its target retention before forgetting occurs (where $`R_i^{\star}(t) \approx 0.90`$). Consequently, for any given card, there are very few observations past its scheduled due time where $`R_i^{\star}(t) < \rho`$. A trivial baseline like `moving_avg` ($`\{0, +\infty\}`$) exploits this by collecting easy $`1 - \rho`$ rewards around the historical scheduler's chosen intervals while rarely getting punished for $`+\infty`$ predictions.
2. **Why FLM-EQS failed:** In [001_Future-Lapse Monotonicity Elementary Quantile Score.md](001_Future-Lapse%20Monotonicity%20Elementary%20Quantile%20Score.md), we added Future-Lapse Monotonicity (FLM) to penalize $`+\infty`$ intervals. However:
   - The `echo` baseline—which estimates the user's typical review interval and outputs $`1.5\times`$ that estimate when recall probability exceeds $`\rho`$—breaks FLM-EQS by avoiding $`+\infty`$ busts without modeling memory.
   - More fundamentally, FLM-EQS breaks unbiasedness: it penalizes even an oracle that outputs the exact true interval $`I_i^{\star}(\rho)`$, systematically favoring conservative schedulers that under-predict intervals.

To evaluate schedulers fairly across time without introducing conservative bias, we use Inverse Propensity Scoring (IPS) (conceptually equivalent to Inverse Probability of Censoring Weighting, IPCW, in survival analysis).

---

## 2. Core Concepts Explained Intuitively

### 2.1 What Is IPS (Inverse Propensity Scoring)?

Imagine you want to know the average temperature of a city over the whole year, but your sensor only records 90% of its readings in summer and 10% in winter. If you take a plain average of the recorded readings, your answer will be heavily biased toward summer.

To fix this, you give each winter reading $`9\times`$ more weight than each summer reading (dividing by the probability of being observed). That restores a balanced view of the whole year.

In spaced repetition logs, each card's review time is unevenly sampled relative to its own forgetting curve:
- Intervals near the historical scheduler's due date (high target retention) are heavily over-represented.
- Intervals past the historical scheduler's due date (where $`R_i^{\star}(t) < \rho`$) are heavily under-represented ("censored" because the card was already reviewed earlier).

Let $`f_i^{\star}(t)`$ be the probability density (or probability mass in discrete `day` mode) that review $`i`$ happens at elapsed time $`t`$, and let $`\pi(t) > 0`$ be a fixed target evaluation distribution over $`[t_{\min}, T_{\max}]`$. To keep finite-sample variance bounded, IPS assigns each review $`i`$ at observed elapsed time $`\Delta_i`$ a clipped importance weight:

$$
w_i = \min\!\left(\frac{\pi(\Delta_i)}{\hat{f}_i(\Delta_i)},\; M\right),
$$

where $`\hat{f}_i(\Delta_i)`$ is a learned propensity model's predicted density (or PMF) at $`\Delta_i`$, and $`M > 0`$ is a fixed weight cap (default $`M = 20`$).

- Reviews at common intervals (high $`\hat{f}_i(\Delta_i)`$) get smaller weights.
- Reviews at rare intervals (low $`\hat{f}_i(\Delta_i)`$) get larger weights, capped at $`M`$.

**Choice of target distribution $`\pi(t)`$ (Log-Uniform vs. Linear Uniform):**  
In practice, we choose a log-uniform target distribution rather than a linear uniform one:
- In continuous `sec` mode on $`[t_{\min}, T_{\max}]`$ ($`1\text{ s}`$ to $`3650\text{ d}`$): $`\pi(t) = \frac{1}{t \ln(T_{\max}/t_{\min})}`$.
- In discrete `day` mode on $`\{1, 2, \dots, T_{\max}\}`$: $`\pi(d) = \frac{1/d}{\sum_{k=1}^{T_{\max}} 1/k}`$.

Why log-uniform instead of linear uniform? As proved in Section 3.1, any strictly positive target distribution $`\pi(t) > 0`$ is completely unbiased for the true interval $`I_i^{\star}(\rho)`$—using log-uniform does not introduce any bias. What $`\pi(t)`$ controls is how errors are weighted across timescales:
- A linear uniform distribution on $`(0, 3650]`$ days puts 90% of its mass on intervals $`> 365`$ days and less than 0.8% on $`[1, 30]`$ days, causing extreme tail weights and collapsing ESS because real logs are sparse at multi-year intervals.
- A log-uniform distribution weights each order of magnitude equally ($`1\text{–}10\text{ d}`$, $`10\text{–}100\text{ d}`$, $`100\text{–}1000\text{ d}`$), matching the exponential interval growth of spaced repetition while dramatically improving ESS and finite-sample stability.

The IPS-EQS per-review score is simply the weighted version of `000`:

$$
s_i^{\mathrm{IPS}}(I_i, \rho) = w_i \cdot s_i(I_i, \rho) = w_i \cdot \mathbf{1}[\Delta_i \le I_i(\rho)] \cdot (y_i - \rho).
$$

For a single user $`u`$ with $`N_u`$ evaluated reviews and total weight $`W_u = \sum_{i=1}^{N_u} w_{u,i}`$, any constant rescaling of $`w_{u,i}`$ cancels in that user's own skill ratio. Across multiple users ($`U > 1`$), however, the benchmark aggregates via user-level macro-averaging with per-user self-normalized (Hájek) weights $`\tilde{w}_{u,i} = N_u w_{u,i} / W_u`$, yielding per-user means $`\bar{s}_u = \frac{1}{W_u}\sum_{i=1}^{N_u} w_{u,i}\, s_{u,i}(I_{u,i}, \rho)`$ and $`\bar{o}_u = \frac{1}{W_u}\sum_{i=1}^{N_u} w_{u,i}\,(1 - \rho)\, y_{u,i}`$:

$$
S_{\mathrm{IPS}}@\rho = \frac{\frac{1}{U}\sum_{u=1}^{U} \bar{s}_u}{\frac{1}{U}\sum_{u=1}^{U} \bar{o}_u} = \frac{\sum_{u=1}^{U} \left(\frac{1}{W_u}\sum_{i=1}^{N_u} w_{u,i}\, s_{u,i}(I_{u,i}, \rho)\right)}{\sum_{u=1}^{U} \left(\frac{1}{W_u}\sum_{i=1}^{N_u} w_{u,i}\, (1 - \rho)\, y_{u,i}\right)}.
$$

> [!NOTE]
> **Per-user self-normalization does *not* cancel across users ($`U > 1`$):** because $`W_u`$ varies across users, dividing each user by $`W_u`$ intentionally gives every user equal total weight in the cross-user ratio (preventing users with large average IPS weights from dominating the macro-average). This is a Hájek user-macro ratio estimator—distinct from unnormalized Horvitz–Thompson pooling (`normalize_weights=False`), which weights users in proportion to their mean IPS weight $`W_u / N_u`$.

---

### 2.2 What Is a Propensity Model?

A propensity model is a model that predicts when the next review will happen—not whether the user will remember or forget.

Given a card's causal history up to review $`i - 1`$ (denoted $`\mathcal{H}_{i-1}`$), the propensity model outputs a probability distribution $`\hat{f}_i(t)`$ (with cumulative distribution $`\hat{F}_i(t) = \Pr(\Delta_i \le t \mid \mathcal{H}_{i-1})`$) over the elapsed time $`\Delta_i`$.

Crucially, during training and inference, the propensity model never sees the actual outcome $`y_i`$ (recall or lapse at review $`i`$).

---

### 2.3 What Is PIT (Probability Integral Transform)?

How do we know if our propensity model $`\hat{F}_i(t)`$ actually matches the real distribution of review times? We use the Probability Integral Transform (PIT).

- **Continuous mode (`sec`):** For each observed review $`i`$ at elapsed time $`\Delta_i`$, we compute:

  $$
  u_i = \hat{F}_i(\Delta_i) \in [0, 1].
  $$

- **Discrete mode (`day`):** When $`\Delta_i \in \{1, 2, \dots, T_{\max}\}`$ is an integer number of days, the raw CDF $`\hat{F}_i(\Delta_i)`$ is systematically right-shifted even for an exact model because probability mass concentrates at discrete points (e.g., $`\Delta_i = 1`$). Following standard practice for discrete distributions, we use the randomized PIT:

  $$
  u_i \sim \mathrm{Uniform}\!\big[\hat{F}_i(\Delta_i - 1),\; \hat{F}_i(\Delta_i)\big] \in [0, 1],
  $$

  which is exact $`\mathrm{Uniform}[0, 1]`$ whenever the discrete PMF is calibrated.

In plain English, $`u_i`$ asks: "At what percentile of my propensity model's prediction did the review actually occur?"

If the propensity model is well-calibrated:
- 10% of actual reviews should fall in the bottom 10% of predictions ($`u_i \in [0, 0.1]`$),
- 10% should fall in $`[0.1, 0.2]`$, and so on.

Therefore, a well-calibrated propensity model produces a flat ($`\mathrm{Uniform}[0, 1]`$) distribution of $`u_i`$ values, quantified by the Kolmogorov–Smirnov (KS) distance $`\sup_{u \in [0, 1]} |\hat{G}(u) - u|`$ (lower is better):
- **U-shaped histogram:** the model is overconfident (predicted distributions are too narrow, so many observations land in the tails).
- **Hump-shaped histogram:** the model is underconfident (predicted distributions are too wide).
- **Tilted left or right:** the model systematically predicts too early or too late.

---

### 2.4 What Is ESS (Effective Sample Size)?

Even if an estimator is unbiased on average, a single huge weight can ruin a finite-sample estimate. Suppose you have $`N = 1{,}000`$ reviews, and one review gets weight $`w_1 = 10{,}000`$ while the other 999 get weight $`w_i = 1`$. Your "1,000-review average" is really controlled by just one data point.

Effective Sample Size (ESS) (Kish's formula) measures how many equally-weighted samples your weighted dataset is effectively worth:

$$
\mathrm{ESS} = \frac{\left(\sum_{i=1}^{N} w_i\right)^2}{\sum_{i=1}^{N} w_i^2} \in [1, N], \qquad \text{ESS Ratio} = \frac{\mathrm{ESS}}{N} \in (0, 1].
$$

- If all weights are equal ($`w_i = c`$), $`\mathrm{ESS} = N`$ (100% efficiency).
- If one weight dominates all others, $`\mathrm{ESS} \approx 1`$.

A healthy ESS means no small handful of extreme weights is hijacking the benchmark score, keeping statistical variance under control.

---

## 3. Proof: IPS-EQS Is Unbiased and Preserves `000` Properties

We build directly on the notation of [000_Elementary Quantile Score.md](000_Elementary%20Quantile%20Score.md) and [001_Future-Lapse Monotonicity Elementary Quantile Score.md](001_Future-Lapse%20Monotonicity%20Elementary%20Quantile%20Score.md).

Fix a review $`i`$ and condition on the card's history $`\mathcal{H}_{i-1}`$. Let:
- $`R_i^{\star}(t) = \Pr(Y_i = 1 \mid \Delta_i = t, \mathcal{H}_{i-1})`$ be the true strictly decreasing forgetting curve,
- $`I_i^{\star}(\rho) = (R_i^{\star})^{-1}(\rho)`$ be the true $`\rho`$-quantile interval,
- $`f_i^{\star}(t)`$ be the true elapsed-time density of $`\Delta_i`$ given $`\mathcal{H}_{i-1}`$,
- $`\pi(t) > 0`$ be any fixed strictly positive target evaluation density on $`[t_{\min}, T_{\max}]`$ (in our implementation, log-uniform $`\pi(t) \propto 1/t`$).

### 3.1 Exact Unbiasedness Under a True Propensity Model (For Any Positive $`\pi(t)`$)

Assume the propensity model is exact ($`\hat{f}_i(t) = f_i^{\star}(t)`$), unclipped, and satisfies positivity ($`f_i^{\star}(t) > 0`$ wherever $`\pi(t) > 0`$). Using the two-step law of total expectation (first average over recall/lapse $`Y_i`$ at a fixed $`\Delta_i = t`$, then integrate over $`\Delta_i \sim f_i^{\star}(t)`$):

$$
\mathbb{E}\big[s_i^{\mathrm{IPS}}(I_i, \rho)\big]
= \int_{t_{\min}}^{T_{\max}} \frac{\pi(t)}{f_i^{\star}(t)} \cdot \mathbb{E}\big[s_i(I_i, \rho) \mid \Delta_i = t\big] \cdot f_i^{\star}(t)\, dt.
$$

The unknown historical logging density $`f_i^{\star}(t)`$ cancels out completely. Substituting $`\mathbb{E}[s_i(I_i, \rho) \mid \Delta_i = t] = \mathbf{1}[t \le I_i]\big(R_i^{\star}(t) - \rho\big)`$ gives:

$$
\mathbb{E}\big[s_i^{\mathrm{IPS}}(I_i, \rho)\big]
= \int_{t_{\min}}^{\min(I_i, T_{\max})} \big(R_i^{\star}(t) - \rho\big)\, \pi(t)\, dt.
$$

Differentiating with respect to $`I_i \in (t_{\min}, T_{\max})`$ yields:

$$
\frac{\partial}{\partial I_i}\, \mathbb{E}\big[s_i^{\mathrm{IPS}}(I_i, \rho)\big] = \big(R_i^{\star}(I_i) - \rho\big)\, \pi(I_i).
$$

Because $`\pi(I_i) > 0`$ everywhere, $`R_i^{\star}(t) > \rho`$ for $`t < I_i^{\star}(\rho)`$, and $`R_i^{\star}(t) < \rho`$ for $`t > I_i^{\star}(\rho)`$:
- The expected IPS-EQS score is uniquely maximized at the exact true interval $`I_i = I_i^{\star}(\rho)`$, regardless of whether $`\pi(t)`$ is linear uniform or log-uniform.
- Unlike FLM-EQS, there is zero downward shift and zero bias toward conservative schedulers.
- Because log-uniform $`\pi(t) \propto 1/t`$ assigns positive mass across every order of magnitude up to $`T_{\max}`$, $`I_i = +\infty`$ is penalized across the entire tail where $`R_i^{\star}(t) < \rho`$, eliminating both the `moving_avg` and `echo` exploits.

### 3.2 Preservation of `000` Optimum Equivalence and Integral Identities

Because every weight $`w_i > 0`$ is positive and independent of $`I_i(\rho)`$ and $`\rho`$, the IPS-weighted regret $`w_i\, g_i(\rho) = w_i\big(o_i(\rho) - s_i(\rho)\big)`$ remains non-negative ($`w_i\, g_i(\rho) \ge 0`$). Repeating the proofs in [000_Elementary Quantile Score.md](000_Elementary%20Quantile%20Score.md) line by line gives:

1. **Optimum equivalence:** $`\mathrm{LogLoss}_{w} = 0 \iff S_{\mathrm{IPS}}@\rho = 1`$ for all $`\rho \in (0, 1)`$, where $`\mathrm{LogLoss}_w`$ is the $`w_i`$-weighted LogLoss.
2. **Integral over $`\rho \in (0, 1)`$:** Integrating the weighted regret recovers the $`w_i`$-weighted MSE (Brier Score) under uniform weighting and $`\mathrm{LogLoss}_w`$ under $`\tfrac{1}{\rho(1-\rho)}`$ weighting—whose expectations evaluate the memory model across the unbiased target time distribution $`\pi(t)`$ rather than the biased logging distribution $`f_i^{\star}(t)`$.

---

## 4. Why Outcome-Blind Propensity + Clipping + Reasonable PIT & ESS Guarantees Reliable Model Ranking

In practice, no learned propensity model $`\hat{f}_i(t)`$ is 100% identical to $`f_i^{\star}(t)`$, and we cap weights at $`M > 0`$ to control variance. Why can we still trust IPS-EQS to preserve the true optimal scheduler and rank memory models reliably?

### 4.1 Theorem: Outcome-Blind Propensity Models Preserve Strict Properness Even Under Misspecification and Weight Clipping

Suppose the propensity model $`\hat{f}_i(t)`$ and clipping cap $`M > 0`$ satisfy two structural properties:
1. **Outcome-blindness (strict causality):** $`\hat{f}_i(t)`$ is trained and evaluated using only past history $`\mathcal{H}_{i-1}`$; it never observes the current outcome $`y_i`$ (or any future outcomes). Thus, given $`\mathcal{H}_{i-1}`$ and $`\Delta_i = t`$, the clipped weight

   $$
   w_i(t) = \min\!\left(\frac{\pi(t)}{\hat{f}_i(t)},\; M\right)
   $$

   is a deterministic function of $`(t, \mathcal{H}_{i-1})`$ and is conditionally independent of $`Y_i`$.
2. **Positivity:** $`\pi(t) > 0`$, $`f_i^{\star}(t) > 0`$, $`\hat{f}_i(t) > 0`$, and $`M > 0`$ everywhere on $`[t_{\min}, T_{\max}]`$.

Define the effective time-weighting density induced by the (possibly misspecified and clipped) propensity model:

$$
q_i(t) := w_i(t)\cdot f_i^{\star}(t) = \min\!\left(\frac{\pi(t)}{\hat{f}_i(t)},\; M\right)\cdot f_i^{\star}(t) > 0.
$$

Even when $`\hat{f}_i(t) \ne f_i^{\star}(t)`$ and even when clipping $`M`$ is active on tail observations, taking the expectation over $`Y_i`$ and $`\Delta_i`$ gives:

$$
\mathbb{E}\big[s_i^{\mathrm{IPS}}(I_i, \rho)\big]
= \int_{t_{\min}}^{T_{\max}} w_i(t)\, \mathbb{E}\big[s_i(I_i, \rho) \mid \Delta_i = t\big]\, f_i^{\star}(t)\, dt
= \int_{t_{\min}}^{\min(I_i, T_{\max})} \big(R_i^{\star}(t) - \rho\big)\, q_i(t)\, dt.
$$

*(The same proof holds identically in discrete `day` mode by replacing the integral over $`t`$ with a sum over $`d \in \{1, \dots, T_{\max}\}`$.)*

This has two immediate consequences:

1. **The true interval $`I_i^{\star}(\rho)`$ remains the unique global optimum under both misspecification and clipping:**  
   Because $`q_i(t) > 0`$ everywhere and does not depend on $`Y_i`$, the derivative $`\big(R_i^{\star}(I_i) - \rho\big)\, q_i(I_i)`$ still equals zero if and only if $`I_i = I_i^{\star}(\rho)`$. Neither propensity-model error nor weight clipping $`M`$ can shift the optimal interval toward conservative or aggressive predictions.
2. **Monotone improvement toward the truth (dominance preservation):**  
   For any two memory models $`A`$ and $`B`$ proposing intervals $`I_i^{(A)}`$ and $`I_i^{(B)}`$:

   $$
   \mathbb{E}\big[s_i^{\mathrm{IPS}}(I_i^{(A)}, \rho) - s_i^{\mathrm{IPS}}(I_i^{(B)}, \rho)\big]
   = \int_{t_{\min}}^{T_{\max}} \Big(\mathbf{1}[t \le I_i^{(A)}] - \mathbf{1}[t \le I_i^{(B)}]\Big)\big(R_i^{\star}(t) - \rho\big)\, q_i(t)\, dt.
   $$

   Whenever model $`A`$ moves strictly closer to the true $`I_i^{\star}(\rho)`$ than model $`B`$ (i.e., includes times where $`R_i^{\star}(t) > \rho`$ or excludes times where $`R_i^{\star}(t) < \rho`$), the integrand is strictly positive—regardless of the exact shape of $`q_i(t) > 0`$.

   *Scope of Theorem 4.1 (strict properness vs. score-level unbiasedness):* Under propensity misspecification ($`\hat{f}_i \ne f_i^{\star}`$) or active weight clipping ($`M < \infty`$), $`q_i(t) \ne \pi(t)`$, so clipped IPS-EQS is **not** score-level unbiased for the ideal $`\pi(t)`$ target—the absolute score level depends on $`M`$ and $`\hat{f}_i`$, and for two imperfect models whose errors fall on different timescales, their relative margin can depend on $`q_i(t)`$. Theorem 4.1 guarantees that the unique global optimum remains $`I_i^{\star}(\rho)`$ (zero conservative/aggressive shift); keeping $`q_i(t) \approx \pi(t)`$ so that imperfect-model comparisons are stable is why PIT calibration, low clip fraction, and multi-propensity cross-checking in Section 4.2 are essential.

> [!IMPORTANT]
> **Why outcome leakage would break this:** If a propensity model accidentally saw $`y_i`$ (or correlated future outcomes), its weights $`w_i`$ would differ for $`Y_i = 1`$ vs. $`Y_i = 0`$, turning $`R_i^{\star}(t)`$ into a distorted curve $`\tilde{R}_i(t) \ne R_i^{\star}(t)`$ and corrupting model rankings.

### 4.2 Why PIT + ESS + Multiple Propensity Models Close the Statistical Loop

Strict properness in expectation is necessary, but in a finite dataset of $`N`$ reviews we also need $`q_i(t)`$ to stay close to $`\pi(t)`$ and finite-sample variance to stay controlled:

1. **Reasonable PIT ($`u_i \approx \mathrm{Uniform}[0, 1]`$):**  
   Guarantees $`\hat{f}_i(t) \approx f_i^{\star}(t)`$, so the effective evaluation density $`q_i(t)`$ stays close to our intended log-uniform target $`\pi(t)`$—preventing any time region from being silently ignored or over-amplified.
2. **Reasonable ESS (high ESS / $`\mathrm{ESS}/N`$):**  
   Guarantees that the clipped weights $`w_i`$ have bounded variance. By the Law of Large Numbers and concentration bounds, a large ESS ensures the empirical sample average $`\frac{1}{N}\sum_{i=1}^N w_i s_i`$ concentrates tightly around its true expectation $`\mathbb{E}[w_i s_i]`$, so model rankings do not flip due to finite-sample noise.
3. **Cross-validation across multiple propensity models:**  
   Because every outcome-blind propensity model with $`q_i(t) > 0`$ agrees on the true optimum $`I_i^{\star}(\rho)`$, we train multiple independent propensity model architectures (`resmlp_hist`, `mdn`, `lgbm_hist`). If memory model rankings remain consistent across different propensity models (each verified by PIT and ESS), we have strong empirical confirmation that the rankings reflect true scheduling capability rather than propensity-model artifacts.

---

## 5. Propensity Model Diagnostics: PIT & ESS Table

All three models were trained on `configs/splits/pretrain_500_50_train.txt` (500 users, `user_id >= 5000`) with early stopping on `pretrain_500_50_val.txt` (50 users), and evaluated out-of-sample on the disjoint `eval` split (`user_id < 5000`) with weight cap $`M = 20.0`$ under the log-uniform target distribution. `ESS` and `ESS Ratio (%)` report per-user medians across evaluated users; `Max Weight` reflects the configured cap (with clip fraction noted in `Notes`).

| Propensity Model | Mode | NLL / LogLoss ↓ | PIT Calibration (KS ↓) | ESS | ESS Ratio (%) | Max Weight | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `resmlp_hist` | `day` | 2.2494 | 0.0205 | 1,154.4 | 6.70% | 20.0 | 32 features, 128 log bins, 1,000 eval users, 0.48% clipped |
| `resmlp_hist` | `sec` | 0.4309 | 0.0103 | 1,598.9 | 6.25% | 20.0 | 32 features, 128 log bins, 1,000 eval users, 0.57% clipped |
| `mdn` | `day` | 2.1500 | 0.0356 | 992.4 | 5.96% | 20.0 | 34 features, 12 log-normal components, 1,000 eval users, 0.55% clipped |
| `mdn` | `sec` | 0.3503 | 0.0375 | 1,494.0 | 5.92% | 20.0 | 34 features, 12 log-normal components, 1,000 eval users, 0.68% clipped |
| `lgbm_hist` | `day` | 2.3734 | 0.0715 | 1,305.8 | 7.61% | 20.0 | 27 features, 40 quantile log bins, 1,000 eval users, 0.36% clipped |
| `lgbm_hist` | `sec` | 0.5418 | 0.0518 | 1,718.5 | 6.72% | 20.0 | 27 features, 40 quantile log bins, 1,000 eval users, 0.48% clipped |
