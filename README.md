# SRS Benchmark

A benchmark for **Spaced Repetition Schedulers (SRS)**, adapted from [open-spaced-repetition/srs-benchmark](https://github.com/open-spaced-repetition/srs-benchmark).

While the original benchmark focused primarily on next-review recall probability prediction (Log Loss, AUC, and RMSE in bins), a spaced repetition algorithm in practice is a **scheduler**: given a target Desired Retention (DR), it must output a **next review interval** $I_i$ that is neither too short (wasting study time) nor too long (causing avoidable lapses). This repository introduces a strictly causal, prequential (predict-then-refit) offline evaluation pipeline and pairs classic probabilistic metrics with a principled **Scheduling Efficiency** metric that directly evaluates the quality of scheduled intervals from real Anki review logs.

## Results

### Day-level (Without Same-Day Reviews)

<!-- RESULTS_TABLE_DAY_START -->
*TBD — 1,000-user `eval` split results coming soon.*
<!-- RESULTS_TABLE_DAY_END -->

![Day-level Scheduling Efficiency](resources/scheduling_efficiency_day.png)

### Second-level (With Same-Day Reviews)

<!-- RESULTS_TABLE_SEC_START -->
*TBD — 1,000-user `eval` split results coming soon.*
<!-- RESULTS_TABLE_SEC_END -->

![Second-level Scheduling Efficiency](resources/scheduling_efficiency_sec.png)

---

## Metric

Every scheduler is evaluated on three complementary metrics across all users (user-level macro-averaged with 95% bootstrap confidence intervals):

### 1. Scheduling Efficiency (Future-Lapse Monotonicity Elementary Quantile Score)

**What it measures:** How accurately a scheduler places the next review interval $I_i$ as close as possible to—yet strictly before—a card's latent forgetting time $T_i^*$ at a target Desired Retention $\mathrm{DR} = 1 - \tau$ (evaluated across $\mathrm{DR} \in \{70\%, 80\%, 85\%, 88\%, 90\%, 92\%, 94\%, 96\%\}$, with primary $\mathrm{DR} = 90\%$). Unlike Log Loss or AUC, this metric directly evaluates **interval extrapolation and scheduling calibration**, penalizing both overly conservative intervals and over-optimistic interval explosions (e.g., models whose forgetting curves never decay to $0$ or that lack scheduling penalties).

**Mathematical formulation:** Let $\Delta_i$ be the actual elapsed time before review $i$ and $Y_i \in \{0, 1\}$ be the observed recall outcome ($Y_i = 1$ for rating $> 1$, $Y_i = 0$ for a lapse). Under the **Elementary Quantile Score** (Ehm et al., 2016) for quantile level $\tau = 1 - \mathrm{DR}$, whenever the logged review occurred on or before the scheduler's proposed interval ($\Delta_i \le I_i$), the scheduler earns $+\tau$ on a recall ($Y_i = 1$) and pays $-(1-\tau)$ on a lapse ($Y_i = 0$). To prevent trivial gaming via $I_i = +\infty$, we apply the **Future-Lapse Monotonicity Upper Bound**: extra successful reviews cannot shorten a memory's latent lifespan, so if the card later lapses at cumulative elapsed time $\Delta_{\mathrm{lapse}, i}$ from the prior review (with $\Delta_{\mathrm{lapse}, i} = +\infty$ if no subsequent lapse occurs), then $T_i^* \le \Delta_{\mathrm{lapse}, i}$ is guaranteed. Whenever $I_i \ge \Delta_{\mathrm{lapse}, i}$, the proposed interval is proven too long and receives $-(1-\tau)$ instead of $+\tau$:

$$
s_i(I_i, \tau) = \mathbf{1}[\Delta_i \le I_i] \cdot \Big[ -(1-\tau)\,\mathbf{1}[I_i \ge \Delta_{\mathrm{lapse}, i}] + \tau\,\mathbf{1}[Y_i = 1 \;\land\; I_i < \Delta_{\mathrm{lapse}, i}] \Big]
$$

To eliminate right-censoring bias near the end of a user's log without peeking at future outcomes, only reviews occurring at least $H = 180$ calendar days before the end of that user's review log are scored. For each user $u \in \{1, \dots, U\}$, let $\bar{s}_u(\tau) = \frac{1}{N_u}\sum_{i=1}^{N_u} s_{u,i}(I_{u,i}, \tau)$ be the user's mean raw score and $\bar{o}_u(\tau) = \frac{1}{N_u}\sum_{i=1}^{N_u} \tau\, Y_{u,i}$ be the user's mean oracle score. The aggregate **Scheduling Skill Score** across users is the ratio of user-level means (preserving strict properness while avoiding small-denominator variance from low-retention users):

$$
\mathrm{Skill}(\tau) = \frac{\frac{1}{U}\sum_{u=1}^{U} \bar{s}_u(\tau)}{\frac{1}{U}\sum_{u=1}^{U} \bar{o}_u(\tau)}
$$

where $\mathrm{Skill} = 1.0$ is the oracle upper bound, $\mathrm{Skill} = 0.0$ corresponds to the trivial $I_i = 0$ baseline, and $\mathrm{Skill} < 0$ indicates intervals worse than trivial scheduling. Overall scheduling efficiency is summarized in the leaderboards by `Scheduling@90%` ($\tau = 0.10$) and `Scheduling@80%` ($\tau = 0.20$), alongside the full curve across all 8 target DRs.

### 2. Log Loss (Binary Cross-Entropy)

**What it measures:** A strictly proper scoring rule that evaluates the probabilistic calibration and sharpness of the predicted recall probability $\hat{p}_i \in (0, 1)$ at the actual elapsed time $\Delta_i$. Lower is better.

**Mathematical formulation:** For a user with $N$ evaluated reviews and binary outcomes $y_i \in \{0, 1\}$:

$$
\mathrm{LogLoss} = -\frac{1}{N} \sum_{i=1}^{N} \Big[ y_i \log(\hat{p}_i) + (1 - y_i) \log(1 - \hat{p}_i) \Big]
$$

### 3. AUC (Area Under the ROC Curve)

**What it measures:** Rank-order discrimination—the probability that a randomly chosen recalled review ($y_i = 1$) receives a higher predicted recall probability than a randomly chosen lapsed review ($y_j = 0$). AUC is invariant to monotone probability rescaling and therefore isolates discrimination from calibration. Higher is better ($0.5$ is random, $1.0$ is perfect).

**Mathematical formulation:** Let $P = \{i : y_i = 1\}$ and $N = \{j : y_j = 0\}$:

$$
\mathrm{AUC} = \frac{1}{|P|\,|N|} \sum_{i \in P} \sum_{j \in N} \left( \mathbf{1}[\hat{p}_i > \hat{p}_j] + \frac{1}{2}\mathbf{1}[\hat{p}_i = \hat{p}_j] \right)
$$

---

## Evaluation

### Dataset & 1,000-User Evaluation Split

All algorithms are evaluated on the **exact same 1,000 Anki users** defined in [`configs/splits/eval.txt`](configs/splits/eval.txt), drawn from [open-spaced-repetition/anki-revlogs-10k-id](https://huggingface.co/datasets/open-spaced-repetition/anki-revlogs-10k-id). A stratified 10-user development split ([`configs/splits/dev.txt`](configs/splits/dev.txt)) is also provided for fast iteration.

To ensure **zero pretraining leakage** when comparing neural and non-neural models, all 1,000 evaluation users satisfy:
- `user_id <= 4999` and disjoint from both the legacy 5k–10k RWKV pretraining split and the 8k `anki-rwkv` training split,
- calendar log span $\ge 210$ days (guaranteeing $\ge 30$ days of scorable history before the 180-day follow-up cutoff),
- $\ge 200$ day-level reviews, and
- overall pass rate in $[0.05, 0.995]$.

All per-user logs are preprocessed into sorted, strictly observable review tables (no future columns) cached under `data/processed/user_<id>.parquet`.

### Evaluation Modes & Lifecycle Stages

Each scheduler is evaluated in two modes:
- **`day` (Day-level / Without Same-Day Reviews):** Evaluates reviews with `elapsed_days > 0`, using integer `elapsed_days`.
- **`sec` (Second-level / With Same-Day Reviews):** Evaluates all reviews with `elapsed_seconds > 0`, using fractional days `elapsed_seconds / 86400`.

Metrics are additionally sliced by post-hoc user lifecycle stages (`all`, `early: [0, 500)`, `mid: [500, 5000)`, `late: [5000, ∞)`) to reveal cold-start vs. long-horizon behavior.

### Strictly Prequential (Predict-Then-Refit) Fitting Schedule

Unlike the legacy benchmark's `TimeSeriesSplit` (which discarded the first fold), this benchmark is **strictly prequential**:
1. Every trainable scheduler starts from its official default parameters (`init_w`) and predicts from the very first non-initial review onward.
2. Refitting is triggered at power-of-two milestones of cumulative eligible past reviews:
   ```python
   REFIT_REVIEW_COUNTS = tuple(2**k for k in range(6, 25))  # 64, 128, 256, 512, 1024, ...
   ```
3. When the cumulative eligible review count reaches a milestone $m$, the milestone review itself is **predicted first**, and only then is a fresh model initialized at `init_w` and fitted on the strictly past $m$ eligible reviews (`< current_idx`) before predicting the next segment.
4. Zero future leakage is enforced by an automated causality harness ([`tests/test_causality.py`](tests/test_causality.py)) verifying prefix-truncation invariance and current-label masking.

---

## Algorithm

Input feature abbreviations: **IL** = integer interval lengths (days), **FIL** = fractional interval lengths (`elapsed_seconds / 86400`), **G** = review grades (`1=Again, 2=Hard, 3=Good, 4=Easy`), **SR** = same-day / short-term reviews.

### FSRS Family (`src/algorithm/fsrs/`)

Three-component memory model tracking stability ($S$), difficulty ($D$), and retrievability ($R$). See the [FSRS Algorithm Wiki](https://github.com/open-spaced-repetition/fsrs4anki/wiki/The-Algorithm). Each major version inherits directly from `FSRSBase` (no cross-major-version inheritance).

- **`fsrs_v1`** (7 params | IL, G): Initial experimental FSRS with exponential forgetting curve $0.9^{t/S}$ and lapse-count failure stability. Trained with Adam (`lr=0.04`, 5 epochs, batch size 512) + CosineAnnealingLR and parameter clipping; closed-form interval inversion.
- **`fsrs_v2`** (14 params | IL, G): Adds difficulty mean reversion and power-law post-lapse stability on $(D, S, R)$ with $0.9^{t/S}$ forgetting curve; closed-form interval inversion.
- **`fsrs_v3`** (13 params | IL, G): First public FSRS release; simplifies initial stability and post-lapse stability; closed-form interval inversion.
- **`fsrs_v4`** (17 params | IL, G): First version integrated into Anki; switches to power-law forgetting curve $(1 + t / 9S)^{-1}$ and adds Hard penalty / Easy bonus.
  - *Special treatment:* Matching the official reference, initial stabilities $w_{0..3}$ are pre-fitted on second reviews (`lengths == 1`) via `scipy.optimize.minimize` with geometric interpolation for missing first ratings, then frozen (`grad[:4] = 0`) while Adam trains $w_{4..16}$ on reviews with `lengths >= 2` (`i > 2`).
- **`fsrs_v4_5`** (17 params | IL, G): Updates the forgetting curve to $(1 + \tfrac{19}{81} t/S)^{-0.5}$ and caps post-lapse stability at the pre-lapse stability.
  - *Special treatment:* Uses separate default weights for `day` vs. `sec` modes while retaining the FSRS-4 prior for initial-stability pre-fitting, matching the official reference.
- **`fsrs_v5`** (19 params | IL, G, SR): Adds a same-day short-term stability update (`elapsed < 1`), linear difficulty damping, and L2 prior regularization anchored at the post-S0-init weights. Trains all 19 parameters on all eligible reviews.
- **`fsrs_v6` / `fsrs_v6_default` / `fsrs_v6_recency`** (21 params | IL, G, SR): Adds a trainable forgetting curve decay exponent $-w_{20}$ (with log-space stabilized factor) and stability-dependent short-term damping $S^{-w_{19}}$.
  - `fsrs_v6_default` uses factory default parameters without per-user refitting; `fsrs_v6_recency` applies cubic recency weighting (`0.25 + 0.75 * x^3`) during refitting.
- **`fsrs_v7` / `fsrs_v7_default` / `fsrs_v7_recency` / `fsrs_v7_sched_penalties` / `fsrs_v7_recency_sched_penalties`** (34 params | FIL, G, SR): Dual-stability FSRS-7 with separate long-term and short-term stability traces $(S_{\text{long}}, S_{\text{short}}, D)$ and a mixed dual-trace forgetting curve. Trained with `Adam(lr=0.0118, betas=(0.70, 0.98))` for 9 epochs with L2 prior and cross-parameter monotonicity constraints ($w_0 \le w_1 \le w_2 \le w_3$, $w_{25} \le w_{26}$); no S0 pre-training. Intervals are inverted via vectorized 24-step log-space bisection over $[1\text{s}, 36500\text{d}]$.
  - `sched_penalties` variants add the official differentiable scheduling penalties (Newton root-finding in $\log t$ + implicit-function-theorem lift) penalizing extreme interval growth and sub-10-minute intervals at 99% DR.
  - *Special treatment:* **FSRS-7 always runs internally on fractional second-level intervals (`elapsed_seconds / 86400`), even when evaluated in `mode="day"`**, matching the official `--short --secs --equalize_test_with_non_secs` protocol. Feeding integer `elapsed_days = 0` for same-day reviews would set $R(0) = 1$ and break both the short-term trace recurrence and short-term parameter gradients.

### SBD (`src/algorithm/sbd/`)

- **`sbd`** (7 params | FIL, G, SR): Stability, Brittleness, Difficulty ([paper](https://doi.org/10.5281/zenodo.22727105)). Tracks $(\log S, g, n)$ with a power-law forgetting curve incorporating brittleness and difficulty-dependent shape $\beta(n)$. Intervals are inverted in closed form in log-space over $[1\text{s}, 36500\text{d}]$.
  - *Special treatment:* Following the official implementation, SBD is optimized with **full-batch L-BFGS** (`strong_wolfe`, up to 200 iterations) on recency-weighted BCE (`0.0667 + 0.9333 * x^11.25`) plus scaled L2 prior (reverting to default weights if the fit diverges or worsens), and **always uses fractional second-level intervals (`elapsed_seconds / 86400`)** in both `day` and `sec` evaluation modes.

### HLR (`src/algorithm/hlr/`)

- **`hlr`** (3 params | IL/FIL, G): Duolingo's Half-Life Regression ([paper](https://github.com/duolingo/halflife-regression)). Predicts memory half-life $h = 2^{w_0 \sqrt{n_+} + w_1 \sqrt{n_-} + b}$ from prior success/failure counts with exponential forgetting curve $0.5^{t/h}$ and closed-form interval inversion. Trained with Adam (`lr=0.04`, 5 epochs) + CosineAnnealingLR.

### Ebisu v2 (`src/algorithm/ebisu/`)

- **`ebisu_v2`** (0 trainable params | IL/FIL, G): Bayesian Beta-distributed memory model ([docs](https://fasiha.github.io/ebisu/)). Starts each card from $\mathrm{Beta}(0.2, 0.2)$ at half-life $t = 512$ days and updates the posterior via exact moment matching and half-life rebalancing after every review. Implemented in pure NumPy/SciPy (`betaln`, `logsumexp`, `root_scalar`) with no external `ebisu` dependency and numerical parity $< 10^{-10}$ against the official package.

### DASH Family (`src/algorithm/dash/`)

Memory models based on Difficulty, Ability, and Study History ([DASH thesis](https://scholar.colorado.edu/concern/graduate_thesis_or_dissertations/zp38wc97m); [DASH[MCM] & DASH[ACT-R] paper](https://www.politesi.polimi.it/retrieve/b39227dd-0963-40f2-a44b-624f205cb224/2022_4_Randazzo_01.pdf)). Trained with Adam (`lr=0.04`, 5 epochs) + CosineAnnealingLR.
- **`dash`** (9 params | IL/FIL, G, SR): Logistic regression on $\log(1 + x)$ counts of total and successful reviews in 4 time windows (`1d, 7d, 30d, ∞`).
- **`dash_mcm`** (9 params | IL/FIL, G, SR): Replaces hard step windows with smooth exponential decay weights $e^{-\text{age}/\tau_k}$ ($\tau = 0.2434, 1.9739, 16.0090, 129.8426$ days).
- **`dash_act_r`** (5 params | IL/FIL, G, SR): Power-law activation sum over past review ages with clipping $w_0, w_1 \ge 0.001$.
- *Special treatment:* Matching the official reference, `day` mode builds features from long-term history (retaining initial reviews and filtering `elapsed_days == 0`), while `sec` mode retains same-day reviews. Intervals are obtained by shifting past review ages by candidate $t$ and running 30-step vectorized log-space bisection over $[1\text{s}, 36500\text{d}]$. Because logistic models with positive intercept $b > 0$ have $R(\infty) = \sigma(b) > 0$, intervals can hit the upper bound when $\mathrm{DR} < R(\infty)$—a structural limitation directly surfaced by the Scheduling Efficiency metric.

### ACT-R (`src/algorithm/act_r/`)

- **`act_r`** (5 params | IL/FIL, SR): Declarative memory activation model ([paper](http://act-r.psy.cmu.edu/wordpress/wp-content/themes/ACT-R/workshops/2003/proceedings/46.pdf)). Computes base-level activation recursively from cumulative presentation times (without using review grades) and maps activation to recall via a logistic threshold. Trained with Adam (`lr=0.04`, 5 epochs, clipped to reference bounds, 64-presentation training cutoff) + CosineAnnealingLR; intervals inverted via 30-step vectorized log-space bisection.

### SM-2 Family (`src/algorithm/sm2/`)

Classic rule-based and parameterized SuperMemo-2 schedulers:
- **`sm2`** (0 trainable params | G): Classic SuperMemo-2 with fixed ease-factor update ($EF \ge 1.3$, initial intervals 1d / 6d).
  - *Special treatment:* Because classic SM-2 has no forgetting curve and does not predict recall probabilities, it outputs `p_recall = NaN` (propagating cleanly to `NaN` / `—` in LogLoss and AUC) and emits its rule-based interval directly across all target DRs.
- **`sm2_anki`** (7 params | IL/FIL, G): Parameterized Anki 24.11 SM-2 scheduler (graduating/easy/hard/new intervals, starting ease, easy bonus, interval multiplier, early vs. non-early review rules) with $0.9^{t/\mathrm{ivl}}$ forgetting curve and closed-form interval inversion. Trained with Adam (`lr=0.04`, 5 epochs) + CosineAnnealingLR and Anki parameter clipping.
- **`sm2_trainable`** (6 params | IL/FIL, G): Differentiable SM-2 with quadratic ease-factor update, $0.9^{t/\mathrm{ivl}}$ forgetting curve, and closed-form interval inversion. Trained with Adam (`lr=0.04`, 5 epochs) + CosineAnnealingLR and parameter clipping.

### Logistic Regression (`src/algorithm/logistic_regression/`)

- **`logistic_regression`** (34 params | IL, FIL, G, SR): 34-feature logistic regression matching the official reference (`AdamW(lr=0.2, wd=0.3, betas=(0.0, 0.85))` + CosineAnnealingLR, quartic recency weighting, 10 epochs). Intervals are inverted in closed form across the piecewise-linear log-time branches (`same-day` vs. `non-same-day`).

### Statistical Baselines (`src/algorithm/baseline/`)

- **`avg`** (0 params | ---): Strictly causal running mean of prior review outcomes (starting at `0.9`).
- **`moving_avg`** (0 params | ---): Strictly causal online logit moving average ($\ell \leftarrow \ell + 0.3(y - \sigma(\ell))$, initialized at $\ell = 1.2$).
- *Special treatment:* Neither baseline models a forgetting curve $R(t)$, so both output `intervals = NaN` (propagating cleanly to `NaN` / `—` in Scheduling Efficiency and excluded from scheduling curves) and serve strictly as LogLoss / AUC baselines.

---

## How to Run

### 1. Installation

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/). Choose the PyTorch extra matching your hardware (`cpu`, `cu126`, or `rocm`):

```bash
git clone https://github.com/Logiquo/srs-benchmark.git
cd srs-benchmark

# CPU (recommended for multi-process non-NN algorithms)
uv sync --extra cpu --extra dev

# Or CUDA 12.6 / ROCm 6.4
# uv sync --extra cu126 --extra dev
# uv sync --extra rocm --extra dev
```

### 2. Download & Prepare Data

Download [open-spaced-repetition/anki-revlogs-10k-id](https://huggingface.co/datasets/open-spaced-repetition/anki-revlogs-10k-id) into `data/anki-revlogs-10k-id`, then preprocess into sorted per-user parquet files:

```bash
# Prepare only the 10-user dev split or the 1,000-user eval split
.venv/bin/python main.py prepare --split dev --workers 8
.venv/bin/python main.py prepare --split eval --workers 8
```

### 3. List Registered Schedulers

```bash
.venv/bin/python main.py list
```

### 4. Run Prequential Inference & Evaluation

When running multi-process CPU inference with PyTorch, set `OMP_NUM_THREADS=1` to avoid OpenMP thread contention:

```bash
# Run inference for an algorithm on the dev or eval split
OMP_NUM_THREADS=1 .venv/bin/python main.py infer --algo fsrs_v7_recency_sched_penalties --split dev --mode day --workers 8
OMP_NUM_THREADS=1 .venv/bin/python main.py infer --algo fsrs_v7_recency_sched_penalties --split dev --mode sec --workers 8

# Evaluate all cached predictions and write JSON summaries to artifacts/results/<mode>/<split>/
.venv/bin/python main.py eval --split dev --mode day
.venv/bin/python main.py eval --split dev --mode sec
```

Configuration defaults (target DRs, 180-day follow-up horizon, lifecycle stages, bootstrap settings) live in [`configs/benchmark.toml`](configs/benchmark.toml).

### 5. Run Tests & Static Checks

```bash
.venv/bin/pytest -v
.venv/bin/ruff check src tests
uvx pyright --pythonpath .venv/bin/python src/algorithm
```
