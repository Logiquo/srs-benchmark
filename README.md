# SRS Benchmark

A benchmark for **Spaced Repetition Schedulers (SRS)**, adapted from [open-spaced-repetition/srs-benchmark](https://github.com/open-spaced-repetition/srs-benchmark).

While the original benchmark focused primarily on next-review recall probability prediction (Log Loss, AUC, and RMSE in bins), a spaced repetition algorithm in practice is a **scheduler**: given a target Desired Retention (DR), it must output a **next review interval** $I_i$ that is neither too short (wasting study time) nor too long (causing avoidable lapses). This repository introduces a strictly causal, prequential (predict-then-refit) offline evaluation pipeline and pairs classic probabilistic metrics with a principled **Scheduling Efficiency** metric that directly evaluates the quality of scheduled intervals from real Anki review logs.

## Results

> **Interactive Dashboard:** [Open Interactive Results Explorer](https://raw.githack.com/Logiquo/srs-benchmark/main/resources/index.html) (compare modes, lifecycle stages, and all schedulers interactively)

### Day-level (Without Same-Day Reviews)

<!-- RESULTS_TABLE_DAY_START -->
*eval split (1000 users, 37,819,854 evaluated reviews, 180-day follow-up horizon, stage=`all`). Sorted by LogLoss ↓.*

| Algorithm | Scheduling@90% ↑ | Scheduling@80% ↑ | LogLoss ↓ | AUC ↑ | Users |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `moving_avg` | -0.5891 ± 0.0587 | -0.2066 ± 0.0468 | **0.3394 ± 0.0096** | 0.7082 ± 0.0055 | 1000 |
| `fsrs_v7_recency` | +0.0726 ± 0.0261 | +0.2193 ± 0.0232 | 0.3437 ± 0.0094 | **0.7236 ± 0.0052** | 1000 |
| `fsrs_v7` | +0.0656 ± 0.0265 | +0.2181 ± 0.0239 | 0.3453 ± 0.0094 | 0.7193 ± 0.0053 | 1000 |
| `fsrs_v7_sched_penalties` | +0.1287 ± 0.0234 | +0.2734 ± 0.0218 | 0.3456 ± 0.0094 | 0.7205 ± 0.0052 | 1000 |
| `logistic_regression` | -0.0208 ± 0.0317 | +0.1810 ± 0.0253 | 0.3457 ± 0.0093 | 0.7152 ± 0.0053 | 1000 |
| `fsrs_v7_rece..ed_penalties` | +0.1501 ± 0.0208 | +0.2967 ± 0.0208 | 0.3457 ± 0.0093 | 0.7226 ± 0.0050 | 1000 |
| `sbd` | +0.0346 ± 0.0284 | +0.2061 ± 0.0238 | 0.3471 ± 0.0094 | 0.7181 ± 0.0050 | 1000 |
| `fsrs_v7_recency(day)` | -0.0029 ± 0.0302 | +0.1385 ± 0.0275 | 0.3517 ± 0.0096 | 0.7168 ± 0.0047 | 1000 |
| `fsrs_v7(day)` | -0.0002 ± 0.0300 | +0.1368 ± 0.0276 | 0.3525 ± 0.0096 | 0.7122 ± 0.0049 | 1000 |
| `fsrs_v7_sche..nalties(day)` | +0.0753 ± 0.0249 | +0.2001 ± 0.0249 | 0.3528 ± 0.0096 | 0.7127 ± 0.0050 | 1000 |
| `fsrs_v7_rece..nalties(day)` | +0.1062 ± 0.0234 | +0.2425 ± 0.0235 | 0.3547 ± 0.0096 | 0.7161 ± 0.0047 | 1000 |
| `fsrs_v6_recency` | +0.1638 ± 0.0226 | +0.3185 ± 0.0201 | 0.3562 ± 0.0101 | 0.7037 ± 0.0055 | 1000 |
| `fsrs_v6` | +0.1566 ± 0.0226 | +0.3152 ± 0.0200 | 0.3573 ± 0.0101 | 0.7012 ± 0.0055 | 1000 |
| `fsrs_v7_default` | +0.1011 ± 0.0256 | +0.2290 ± 0.0250 | 0.3618 ± 0.0098 | 0.7118 ± 0.0054 | 1000 |
| `fsrs_v6_default` | +0.1829 ± 0.0211 | +0.3444 ± 0.0205 | 0.3674 ± 0.0094 | 0.7021 ± 0.0053 | 1000 |
| `fsrs_v5` | +0.1435 ± 0.0248 | +0.3617 ± 0.0184 | 0.3728 ± 0.0109 | 0.6989 ± 0.0056 | 1000 |
| `fsrs_v4_5` | +0.1511 ± 0.0242 | +0.3584 ± 0.0196 | 0.3741 ± 0.0106 | 0.6911 ± 0.0056 | 1000 |
| `dash` | -0.2102 ± 0.0421 | -0.0801 ± 0.0394 | 0.3757 ± 0.0101 | 0.6365 ± 0.0057 | 1000 |
| `dash_mcm` | -0.0730 ± 0.0321 | +0.0085 ± 0.0336 | 0.3764 ± 0.0104 | 0.6386 ± 0.0057 | 1000 |
| `dash_act_r` | -0.2578 ± 0.0463 | -0.0865 ± 0.0402 | 0.3798 ± 0.0107 | 0.6332 ± 0.0060 | 1000 |
| `fsrs_v4` | +0.1439 ± 0.0244 | +0.3639 ± 0.0197 | 0.3890 ± 0.0120 | 0.6865 ± 0.0055 | 1000 |
| `avg` | -0.4611 ± 0.0617 | -0.2793 ± 0.0494 | 0.3919 ± 0.0112 | 0.5736 ± 0.0050 | 1000 |
| `fsrs_v7_default(day)` | +0.1326 ± 0.0221 | +0.2473 ± 0.0231 | 0.3952 ± 0.0101 | 0.7026 ± 0.0049 | 1000 |
| `act_r` | -0.6054 ± 0.0587 | -0.3107 ± 0.0469 | 0.4562 ± 0.0181 | 0.5319 ± 0.0057 | 1000 |
| `ebisu_v2` | -0.4093 ± 0.0570 | +0.0892 ± 0.0363 | 0.4969 ± 0.0171 | 0.6038 ± 0.0060 | 1000 |
| `fsrs_v3` | +0.0602 ± 0.0280 | +0.3086 ± 0.0225 | 0.5079 ± 0.0261 | 0.6600 ± 0.0059 | 1000 |
| `fsrs_v2` | +0.0356 ± 0.0250 | +0.3062 ± 0.0214 | 0.5314 ± 0.0311 | 0.6498 ± 0.0055 | 1000 |
| `hlr` | -0.1874 ± 0.0377 | +0.1776 ± 0.0273 | 0.5344 ± 0.0260 | 0.6419 ± 0.0061 | 1000 |
| `fsrs_v1` | +0.0356 ± 0.0237 | +0.3096 ± 0.0211 | 0.6329 ± 0.0475 | 0.6310 ± 0.0060 | 1000 |
| `sm2_anki` | +0.0284 ± 0.0237 | +0.2831 ± 0.0243 | 0.6672 ± 0.0562 | 0.6253 ± 0.0055 | 1000 |
| `sm2_trainable` | -0.1015 ± 0.0280 | +0.1958 ± 0.0240 | 0.7602 ± 0.0633 | 0.5960 ± 0.0061 | 1000 |
| `sm2` | -0.1501 ± 0.0379 | +0.2127 ± 0.0186 | — | — | 1000 |
| `echo` | **+0.2309 ± 0.0166** | **+0.3957 ± 0.0152** | — | — | 1000 |
<!-- RESULTS_TABLE_DAY_END -->

![Day-level Scheduling Efficiency](resources/scheduling_efficiency_day.png)

### Second-level (With Same-Day Reviews)

<!-- RESULTS_TABLE_SEC_START -->
*eval split (1000 users, 53,773,113 evaluated reviews, 180-day follow-up horizon, stage=`all`). Sorted by LogLoss ↓.*

| Algorithm | Scheduling@90% ↑ | Scheduling@80% ↑ | LogLoss ↓ | AUC ↑ | Users |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `fsrs_v7_recency` | +0.1048 ± 0.0239 | +0.2251 ± 0.0222 | **0.3218 ± 0.0089** | **0.7510 ± 0.0041** | 1000 |
| `logistic_regression` | -0.0467 ± 0.0368 | +0.1635 ± 0.0251 | 0.3232 ± 0.0091 | 0.7461 ± 0.0044 | 1000 |
| `fsrs_v7` | +0.1005 ± 0.0250 | +0.2247 ± 0.0223 | 0.3234 ± 0.0090 | 0.7473 ± 0.0041 | 1000 |
| `fsrs_v7_rece..ed_penalties` | +0.1556 ± 0.0199 | +0.2866 ± 0.0197 | 0.3237 ± 0.0089 | 0.7495 ± 0.0040 | 1000 |
| `fsrs_v7_sched_penalties` | +0.1447 ± 0.0218 | +0.2706 ± 0.0207 | 0.3237 ± 0.0090 | 0.7480 ± 0.0041 | 1000 |
| `sbd` | +0.0702 ± 0.0249 | +0.2164 ± 0.0214 | 0.3244 ± 0.0091 | 0.7452 ± 0.0041 | 1000 |
| `moving_avg` | -0.8233 ± 0.0608 | -0.3834 ± 0.0489 | 0.3305 ± 0.0096 | 0.7131 ± 0.0052 | 1000 |
| `fsrs_v7_default` | +0.1410 ± 0.0227 | +0.2472 ± 0.0233 | 0.3382 ± 0.0091 | 0.7339 ± 0.0042 | 1000 |
| `dash_mcm` | -0.1688 ± 0.0363 | -0.2295 ± 0.0401 | 0.3523 ± 0.0094 | 0.6578 ± 0.0062 | 1000 |
| `dash` | -0.3731 ± 0.0482 | -0.2964 ± 0.0435 | 0.3557 ± 0.0096 | 0.6458 ± 0.0064 | 1000 |
| `avg` | -0.6323 ± 0.0678 | -0.4592 ± 0.0513 | 0.3745 ± 0.0108 | 0.5745 ± 0.0047 | 1000 |
| `dash_act_r` | -0.4984 ± 0.0536 | -0.3186 ± 0.0477 | 0.3929 ± 0.0106 | 0.5441 ± 0.0071 | 1000 |
| `fsrs_v6_recency` | +0.0757 ± 0.0256 | +0.2777 ± 0.0209 | 0.4050 ± 0.0120 | 0.6698 ± 0.0047 | 1000 |
| `fsrs_v6` | +0.0737 ± 0.0261 | +0.2758 ± 0.0208 | 0.4064 ± 0.0121 | 0.6690 ± 0.0048 | 1000 |
| `fsrs_v4_5` | +0.0923 ± 0.0258 | +0.3486 ± 0.0197 | 0.4103 ± 0.0121 | 0.6997 ± 0.0046 | 1000 |
| `act_r` | -0.5768 ± 0.0539 | -0.3479 ± 0.0469 | 0.4226 ± 0.0133 | 0.5042 ± 0.0058 | 1000 |
| `fsrs_v4` | +0.0300 ± 0.0279 | +0.3293 ± 0.0206 | 0.4664 ± 0.0144 | 0.6850 ± 0.0047 | 1000 |
| `fsrs_v5` | -0.0292 ± 0.0305 | +0.3086 ± 0.0209 | 0.4939 ± 0.0170 | 0.6589 ± 0.0048 | 1000 |
| `fsrs_v6_default` | -0.1617 ± 0.0450 | +0.2258 ± 0.0276 | 0.5046 ± 0.0201 | 0.6448 ± 0.0051 | 1000 |
| `fsrs_v3` | -0.2951 ± 0.0522 | +0.1986 ± 0.0290 | 0.6799 ± 0.0331 | 0.6239 ± 0.0055 | 1000 |
| `fsrs_v2` | -0.2392 ± 0.0405 | +0.2101 ± 0.0255 | 0.6905 ± 0.0292 | 0.6309 ± 0.0049 | 1000 |
| `hlr` | -0.7542 ± 0.0707 | -0.0473 ± 0.0400 | 0.7428 ± 0.0367 | 0.5944 ± 0.0058 | 1000 |
| `fsrs_v1` | -0.3436 ± 0.0521 | +0.1746 ± 0.0289 | 0.7682 ± 0.0370 | 0.5944 ± 0.0057 | 1000 |
| `ebisu_v2` | -0.9309 ± 0.0846 | -0.1420 ± 0.0459 | 0.7973 ± 0.0412 | 0.5835 ± 0.0065 | 1000 |
| `sm2_anki` | -0.4713 ± 0.0673 | +0.1005 ± 0.0377 | 0.8207 ± 0.0460 | 0.5705 ± 0.0067 | 1000 |
| `sm2_trainable` | -0.7598 ± 0.0726 | -0.0556 ± 0.0391 | 0.8604 ± 0.0438 | 0.5446 ± 0.0066 | 1000 |
| `sm2` | -0.7455 ± 0.0753 | +0.0706 ± 0.0343 | — | — | 1000 |
| `echo` | **+0.1981 ± 0.0149** | **+0.3541 ± 0.0136** | — | — | 1000 |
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
- $\ge 10$ scorable reviews after the 180-day follow-up cutoff in both `day` and `sec` modes, and
- both recall and lapse outcomes present in the post-horizon evaluation window (so LogLoss, AUC, and Scheduling are all well-defined across all 1,000 users).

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
  - *Special treatment:* **Standard `fsrs_v7*` variants always run internally on fractional second-level intervals (`elapsed_seconds / 86400`), even when evaluated in `mode="day"`**, matching the official `--short --secs --equalize_test_with_non_secs` protocol. The corresponding **`fsrs_v7*(day)`** variants (`mode="day"` only) match `JSchoreels/anki`'s `include_same_day=false` day-input protocol: integer `elapsed_days` with same-day reviews retained in history (`delta_t = 0`), excluded from training targets (`elapsed_days > 0`), and `s_min = 0.0001`.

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

- **`avg`** (0 params | ---): Strictly causal running mean of prior review outcomes (starting at `0.9`), paired with binary $\{0, +\infty\}$ scheduling ($I_i = +\infty$ if $p_i \ge \mathrm{DR}$, else $0$).
- **`moving_avg`** (0 params | ---): Strictly causal online logit moving average ($\ell \leftarrow \ell + 0.3(y - \sigma(\ell))$, initialized at $\ell = 1.2$), paired with binary $\{0, +\infty\}$ scheduling ($I_i = +\infty$ if $p_i \ge \mathrm{DR}$, else $0$).
- **`echo`** (0 params | IL/FIL, G): Adversarial logging-policy echo baseline with no forgetting curve (`p_recall = NaN`, propagating cleanly to `—` in LogLoss and AUC). Combines **asymmetric zero-interval refusal** (using the strictly causal `moving_avg` pass-rate estimate to emit $I_i = 0$ whenever $\hat{p}_i < \mathrm{DR}$, guaranteeing $0$ score with no penalty) with **logging-policy echo** (tracking the historical Anki logging policy's interval growth via an EMA of $\log(\Delta_t / \Delta_{t,\text{prev}})$ keyed by previous rating and emitting $1.5 \cdot \hat{\Delta}_t$ identically across all target DRs).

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
