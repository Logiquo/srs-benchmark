# Elementary Quantile Score: Equivalence with LogLoss and Integral Representations

This document proves two core properties of the normalized Elementary Quantile Score $`S@\rho`$ (where $`\rho = \mathrm{DR} \in (0, 1)`$ is the target Desired Retention):

1. **Optimum equivalence:** $`\mathrm{LogLoss} = 0 \iff S@\rho = 1`$ for all $`\rho \in (0, 1)`$.
2. **Integral over $`\rho \in (0, 1)`$:** Integrating the per-review regret over $`\rho \in (0, 1)`$ yields $`\tfrac{1}{2}\,\mathrm{MSE}`$ (**Brier Score**) under uniform weighting and **LogLoss** under $`\tfrac{1}{\rho(1-\rho)}`$ weighting.

---

## 1. Setup and Notation

Consider $`N`$ evaluated reviews $`i = 1, \dots, N`$ with at least one recall ($`\sum_{i=1}^{N} y_i > 0`$, so $`\bar{y} := \frac{1}{N}\sum_{i=1}^{N} y_i > 0`$). For each review $`i`$:

- $`\Delta_i > 0`$: actual elapsed time since the previous review.
- $`y_i \in \{0, 1\}`$: observed outcome ($`y_i = 1`$ recall, $`y_i = 0`$ lapse).
- $`\rho = \mathrm{DR} \in (0, 1)`$: target Desired Retention.
- $`R_i(t)`$: the model's strictly decreasing forgetting curve, with predicted recall probability $`p_i = R_i(\Delta_i) \in [0, 1]`$ and scheduled interval $`I_i(\rho)`$ satisfying $`R_i(I_i(\rho)) = \rho`$ (with boundary conventions $`p_i = 1 \Rightarrow I_i(\rho) = +\infty`$ and $`p_i = 0 \Rightarrow I_i(\rho) = 0`$).

Because $`R_i(t)`$ is decreasing in $`t`$, comparing intervals is equivalent to comparing probabilities:

$$
I_i(\rho) \ge \Delta_i \iff p_i \ge \rho.
$$

> [!NOTE]
> Using strict inequality $`I_i(\rho) > \Delta_i \iff p_i > \rho`$ leaves every theorem and proof below unchanged.

---

## 2. Score, Oracle Normalization, and Regret

At target retention $`\rho \in (0, 1)`$, the **Elementary Quantile Score** (Ehm et al., 2016) for review $`i`$ is:

$$
s_i(\rho) = \mathbf{1}[I_i(\rho) \ge \Delta_i] \cdot (y_i - \rho) = \mathbf{1}[p_i \ge \rho] \cdot (y_i - \rho).
$$

An omniscient oracle that knows $`y_i`$ chooses $`p_i \ge \rho`$ when $`y_i = 1`$ (earning $`1 - \rho > 0`$) and $`p_i < \rho`$ when $`y_i = 0`$ (earning $`0`$ rather than $`-\rho < 0`$). Thus the oracle score is:

$$
o_i(\rho) = (1 - \rho)\, y_i,
$$

and the normalized **Scheduling Skill Score** $`S@\rho`$ is:

$$
S@\rho = \frac{\sum_{i=1}^{N} s_i(\rho)}{\sum_{i=1}^{N} o_i(\rho)} = \frac{\sum_{i=1}^{N} s_i(\rho)}{(1 - \rho)\sum_{i=1}^{N} y_i}.
$$

Define the per-review **regret** (gap) $`g_i(\rho) := o_i(\rho) - s_i(\rho)`$:

| Condition | Outcome $`y_i`$ | $`o_i(\rho)`$ | $`s_i(\rho)`$ | $`g_i(\rho) = o_i(\rho) - s_i(\rho)`$ |
| :--- | :---: | :---: | :---: | :---: |
| $`p_i \ge \rho`$ | $`1`$ | $`1 - \rho`$ | $`1 - \rho`$ | $`0`$ |
| $`p_i < \rho`$ | $`1`$ | $`1 - \rho`$ | $`0`$ | $`1 - \rho > 0`$ |
| $`p_i \ge \rho`$ | $`0`$ | $`0`$ | $`-\rho`$ | $`\rho > 0`$ |
| $`p_i < \rho`$ | $`0`$ | $`0`$ | $`0`$ | $`0`$ |

Every entry satisfies $`g_i(\rho) \ge 0`$, and:

$$
1 - S@\rho = \frac{\sum_{i=1}^{N} g_i(\rho)}{(1 - \rho)\sum_{i=1}^{N} y_i} = \frac{\frac{1}{N}\sum_{i=1}^{N} g_i(\rho)}{(1 - \rho)\,\bar{y}}.
$$

---

## 3. Proof: $`\mathrm{LogLoss} = 0 \iff S@\rho = 1`$ for All $`\rho \in (0, 1)`$

Recall $`\mathrm{LogLoss} = \frac{1}{N}\sum_{i=1}^{N} \ell_i`$, where $`\ell_i = -\big[y_i \ln p_i + (1 - y_i)\ln(1 - p_i)\big] \ge 0`$ (with $`0\ln 0 = 0`$).

**Lemma 1:** Since $`g_i(\rho) \ge 0`$ and $`(1 - \rho)\sum_{i=1}^{N} y_i > 0`$, for any fixed $`\rho \in (0, 1)`$:

$$
S@\rho = 1 \iff \forall i,\; g_i(\rho) = 0 \iff \forall i,\;
\begin{cases}
p_i \ge \rho & \text{if } y_i = 1, \\
p_i < \rho   & \text{if } y_i = 0.
\end{cases}
$$

**Lemma 2:** Since $`\ell_i \ge 0`$ for all $`i`$:

$$
\mathrm{LogLoss} = 0 \iff \forall i,\; \ell_i = 0 \iff \forall i,\; p_i = y_i.
$$

### Proof

**($`\Rightarrow`$) Assume $`\mathrm{LogLoss} = 0`$.**  
By Lemma 2, $`p_i = y_i`$ for all $`i`$. For any $`\rho \in (0, 1)`$: if $`y_i = 1`$ then $`p_i = 1 \ge \rho`$; if $`y_i = 0`$ then $`p_i = 0 < \rho`$. By Lemma 1, $`S@\rho = 1`$ for all $`\rho \in (0, 1)`$.

**($`\Leftarrow`$) Assume $`S@\rho = 1`$ for all $`\rho \in (0, 1)`$.**  
Fix any review $`i`$:

- If $`y_i = 1`$ and $`p_i < 1`$, pick $`\rho^{\star} = \frac{p_i + 1}{2} \in (0, 1)`$. Then $`p_i < \rho^{\star}`$, contradicting Lemma 1 for $`S@\rho^{\star} = 1`$. Hence $`p_i = 1 = y_i`$.
- If $`y_i = 0`$ and $`p_i > 0`$, pick $`\rho^{\star} = \frac{p_i}{2} \in (0, 1)`$. Then $`p_i > \rho^{\star}`$, contradicting Lemma 1 for $`S@\rho^{\star} = 1`$. Hence $`p_i = 0 = y_i`$.

Thus $`p_i = y_i`$ for every $`i`$, so $`\mathrm{LogLoss} = 0`$ by Lemma 2. $`\blacksquare`$

---

## 4. Integrating over $`\rho \in (0, 1)`$: Equivalence with MSE and LogLoss

More generally, for *any* predictions $`p_1, \dots, p_N \in [0, 1]`$, integrating the regret $`g_i(\rho)`$ over $`\rho \in (0, 1)`$ recovers standard strictly proper scoring rules (Schervish, 1989; Ehm et al., 2016).

### 4.1 Uniform Integral → MSE (Brier Score)

Integrate $`g_i(\rho)`$ directly over $`\rho \in (0, 1)`$ using the regret table from Section 2.

When $`y_i = 1`$:

$$
\int_{0}^{1} g_i(\rho)\, d\rho = \int_{p_i}^{1} (1 - \rho)\, d\rho = \left[-\frac{(1 - \rho)^2}{2}\right]_{p_i}^{1} = \frac{(1 - p_i)^2}{2}.
$$

When $`y_i = 0`$:

$$
\int_{0}^{1} g_i(\rho)\, d\rho = \int_{0}^{p_i} \rho\, d\rho = \left[\frac{\rho^2}{2}\right]_{0}^{p_i} = \frac{p_i^2}{2}.
$$

In both cases, $`\int_{0}^{1} g_i(\rho)\, d\rho = \frac{1}{2}(y_i - p_i)^2`$. Averaging over $`i = 1, \dots, N`$ and substituting $`\frac{1}{N}\sum_{i=1}^{N} g_i(\rho) = \bar{y}\,(1 - \rho)\,(1 - S@\rho)`$ gives:

$$
\mathrm{MSE} = \frac{1}{N}\sum_{i=1}^{N} (y_i - p_i)^2 = 2\bar{y}\int_{0}^{1} (1 - \rho)\big(1 - S@\rho\big)\, d\rho.
$$

Equivalently, in terms of the raw score $`s_i(\rho)`$ directly:

$$
\frac{1}{N}\sum_{i=1}^{N}\int_{0}^{1} s_i(\rho)\, d\rho = \frac{1}{2}\bar{y} - \frac{1}{2}\,\mathrm{MSE}.
$$

### 4.2 Weighted Integral → LogLoss

Integrating $`g_i(\rho)`$ against the weight $`w(\rho) = \frac{1}{\rho(1 - \rho)}`$ gives:

When $`y_i = 1`$:

$$
\int_{0}^{1} \frac{g_i(\rho)}{\rho(1 - \rho)}\, d\rho = \int_{p_i}^{1} \frac{1 - \rho}{\rho(1 - \rho)}\, d\rho = \int_{p_i}^{1} \frac{1}{\rho}\, d\rho = -\ln(p_i).
$$

When $`y_i = 0`$:

$$
\int_{0}^{1} \frac{g_i(\rho)}{\rho(1 - \rho)}\, d\rho = \int_{0}^{p_i} \frac{\rho}{\rho(1 - \rho)}\, d\rho = \int_{0}^{p_i} \frac{1}{1 - \rho}\, d\rho = -\ln(1 - p_i).
$$

In both cases, the integral equals $`\ell_i`$. Averaging over $`i = 1, \dots, N`$ and substituting $`\frac{1}{N}\sum_{i=1}^{N} g_i(\rho) = \bar{y}\,(1 - \rho)\,(1 - S@\rho)`$ cancels $`(1 - \rho)`$ and yields:

$$
\mathrm{LogLoss} = \bar{y}\int_{0}^{1} \frac{1 - S@\rho}{\rho}\, d\rho.
$$

> [!NOTE]
> Under user-level macro-averaging across $`U`$ users, replacing $`\bar{y}`$ with $`\bar{y}_{\text{macro}} = \frac{1}{U}\sum_{u=1}^{U} \bar{y}_u`$ preserves both identities verbatim.
