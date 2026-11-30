# SRS Benchmark

A benchmark for **Spaced Repetition Schedulers (SRS)**, adapted from [open-spaced-repetition/srs-benchmark](https://github.com/open-spaced-repetition/srs-benchmark).

While the original benchmark focused primarily on next-review recall probability prediction (Log Loss, AUC, and RMSE in bins), a spaced repetition algorithm in practice is a **scheduler**: given a target Desired Retention (DR), it must output a **next review interval** $I_i$ that is neither too short (wasting study time) nor too long (causing avoidable lapses). This repository introduces a strictly causal, prequential (predict-then-refit) offline evaluation pipeline and pairs classic probabilistic metrics with a principled **Scheduling Efficiency** metric that directly evaluates the quality of scheduled intervals from real Anki review logs.

## Results

> **Interactive Dashboard:** [Open Interactive Results Explorer](https://raw.githack.com/Logiquo/srs-benchmark/main/resources/index.html) (compare modes, lifecycle stages, and all schedulers interactively)

### Day-level (Without Same-Day Reviews)

<!-- RESULTS_TABLE_DAY_START -->
*eval split (1000 users, 43,578,105 evaluated reviews, propensity=`ensemble_stack`, stage=`all`). Sorted by LogLoss ↓.*

| Algorithm | Scheduling@90% ↑ | Scheduling@80% ↑ | LogLoss ↓ | AUC ↑ | Users |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `moving_avg` | +0.1392 ± 0.0240 | +0.3852 ± 0.0212 | **0.3413 ± 0.0096** | 0.7168 ± 0.0053 | 1000 |
| `fsrs_v7_recency` | +0.2516 ± 0.0200 | +0.4643 ± 0.0168 | 0.3474 ± 0.0093 | 0.7255 ± 0.0049 | 1000 |
| `lstm_day(jarrett)` | **+0.2708 ± 0.0182** | **+0.4754 ± 0.0156** | 0.3476 ± 0.0091 | **0.7325 ± 0.0048** | 1000 |
| `fsrs_v7_rece..ed_penalties` | +0.2576 ± 0.0189 | +0.4691 ± 0.0161 | 0.3486 ± 0.0093 | 0.7248 ± 0.0048 | 1000 |
| `fsrs_v7` | +0.2441 ± 0.0199 | +0.4598 ± 0.0164 | 0.3492 ± 0.0093 | 0.7212 ± 0.0050 | 1000 |
| `fsrs_v7_sched_penalties` | +0.2526 ± 0.0195 | +0.4660 ± 0.0163 | 0.3492 ± 0.0093 | 0.7223 ± 0.0050 | 1000 |
| `logistic_regression` | +0.2298 ± 0.0219 | +0.4559 ± 0.0171 | 0.3497 ± 0.0093 | 0.7158 ± 0.0048 | 1000 |
| `gru_day(expertium)` | +0.2636 ± 0.0180 | +0.4654 ± 0.0159 | 0.3515 ± 0.0092 | 0.7266 ± 0.0048 | 1000 |
| `sbd` | +0.2370 ± 0.0201 | +0.4578 ± 0.0165 | 0.3520 ± 0.0094 | 0.7187 ± 0.0049 | 1000 |
| `fsrs_v7_recency(day)` | +0.2400 ± 0.0208 | +0.4482 ± 0.0178 | 0.3544 ± 0.0098 | 0.7184 ± 0.0046 | 1000 |
| `fsrs_v7_sche..nalties(day)` | +0.2437 ± 0.0193 | +0.4509 ± 0.0172 | 0.3555 ± 0.0097 | 0.7148 ± 0.0046 | 1000 |
| `fsrs_v7(day)` | +0.2357 ± 0.0201 | +0.4462 ± 0.0174 | 0.3556 ± 0.0096 | 0.7139 ± 0.0046 | 1000 |
| `fsrs_v7_rece..nalties(day)` | +0.2505 ± 0.0191 | +0.4566 ± 0.0174 | 0.3564 ± 0.0098 | 0.7180 ± 0.0045 | 1000 |
| `fsrs_v6_recency` | +0.2372 ± 0.0192 | +0.4532 ± 0.0163 | 0.3595 ± 0.0102 | 0.7057 ± 0.0051 | 1000 |
| `fsrs_v6` | +0.2332 ± 0.0195 | +0.4517 ± 0.0166 | 0.3606 ± 0.0103 | 0.7032 ± 0.0051 | 1000 |
| `fsrs_v7_default` | +0.1846 ± 0.0200 | +0.4261 ± 0.0178 | 0.3654 ± 0.0100 | 0.7116 ± 0.0050 | 1000 |
| `fsrs_v6_default` | +0.1936 ± 0.0176 | +0.4234 ± 0.0161 | 0.3707 ± 0.0098 | 0.7030 ± 0.0050 | 1000 |
| `fsrs_v5` | +0.2145 ± 0.0204 | +0.4467 ± 0.0169 | 0.3753 ± 0.0110 | 0.7010 ± 0.0053 | 1000 |
| `nn_17_day(jarrett)` | +0.1629 ± 0.0200 | +0.4041 ± 0.0173 | 0.3759 ± 0.0098 | 0.6651 ± 0.0055 | 1000 |
| `fsrs_v4_5` | +0.2199 ± 0.0201 | +0.4415 ± 0.0170 | 0.3769 ± 0.0102 | 0.6934 ± 0.0053 | 1000 |
| `dash` | +0.1458 ± 0.0209 | +0.3864 ± 0.0193 | 0.3791 ± 0.0099 | 0.6372 ± 0.0055 | 1000 |
| `dash_mcm` | +0.1657 ± 0.0196 | +0.3909 ± 0.0190 | 0.3791 ± 0.0101 | 0.6397 ± 0.0055 | 1000 |
| `dash_act_r` | +0.1444 ± 0.0228 | +0.3858 ± 0.0202 | 0.3825 ± 0.0101 | 0.6315 ± 0.0055 | 1000 |
| `avg` | +0.0756 ± 0.0245 | +0.2870 ± 0.0260 | 0.3893 ± 0.0103 | 0.5766 ± 0.0047 | 1000 |
| `fsrs_v4` | +0.2064 ± 0.0204 | +0.4364 ± 0.0172 | 0.3909 ± 0.0112 | 0.6887 ± 0.0053 | 1000 |
| `fsrs_v7_default(day)` | +0.1875 ± 0.0177 | +0.4114 ± 0.0170 | 0.3986 ± 0.0104 | 0.7023 ± 0.0046 | 1000 |
| `act_r` | -0.0342 ± 0.0281 | +0.2492 ± 0.0253 | 0.4314 ± 0.0113 | 0.5290 ± 0.0054 | 1000 |
| `ebisu_v2` | -0.1178 ± 0.0421 | +0.2915 ± 0.0266 | 0.5008 ± 0.0170 | 0.6071 ± 0.0058 | 1000 |
| `fsrs_v3` | +0.1376 ± 0.0224 | +0.3960 ± 0.0177 | 0.5106 ± 0.0224 | 0.6617 ± 0.0054 | 1000 |
| `fsrs_v2` | +0.1085 ± 0.0223 | +0.3794 ± 0.0180 | 0.5287 ± 0.0230 | 0.6509 ± 0.0052 | 1000 |
| `hlr` | +0.0713 ± 0.0258 | +0.3808 ± 0.0193 | 0.5383 ± 0.0229 | 0.6423 ± 0.0058 | 1000 |
| `transformer_day(jarrett)` | -0.2934 ± 0.0510 | +0.2005 ± 0.0303 | 0.5391 ± 0.0184 | 0.5298 ± 0.0070 | 1000 |
| `fsrs_v1` | +0.1128 ± 0.0200 | +0.3621 ± 0.0170 | 0.6261 ± 0.0357 | 0.6306 ± 0.0056 | 1000 |
| `sm2_anki` | +0.1001 ± 0.0196 | +0.3359 ± 0.0181 | 0.6534 ± 0.0398 | 0.6256 ± 0.0054 | 1000 |
| `sm2_trainable` | +0.0502 ± 0.0206 | +0.3075 ± 0.0176 | 0.7447 ± 0.0452 | 0.5973 ± 0.0059 | 1000 |
| `sm2` | +0.0221 ± 0.0237 | +0.2535 ± 0.0137 | — | — | 1000 |
<!-- RESULTS_TABLE_DAY_END -->

![Day-level Scheduling Efficiency](resources/scheduling_efficiency_day.png)

### Second-level (With Same-Day Reviews)

<!-- RESULTS_TABLE_SEC_START -->
*eval split (1000 users, 62,218,241 evaluated reviews, propensity=`ensemble_stack`, stage=`all`). Sorted by LogLoss ↓.*

| Algorithm | Scheduling@90% ↑ | Scheduling@80% ↑ | LogLoss ↓ | AUC ↑ | Users |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `fsrs_v7_recency` | +0.3872 ± 0.0171 | +0.5688 ± 0.0146 | **0.3251 ± 0.0088** | 0.7536 ± 0.0040 | 1000 |
| `lstm_sec(jarrett)` | **+0.3932 ± 0.0165** | **+0.5736 ± 0.0145** | 0.3259 ± 0.0090 | **0.7585 ± 0.0040** | 1000 |
| `fsrs_v7_rece..ed_penalties` | +0.3841 ± 0.0170 | +0.5673 ± 0.0145 | 0.3264 ± 0.0088 | 0.7523 ± 0.0039 | 1000 |
| `logistic_regression` | +0.3311 ± 0.0290 | +0.5442 ± 0.0181 | 0.3267 ± 0.0087 | 0.7475 ± 0.0040 | 1000 |
| `fsrs_v7` | +0.3855 ± 0.0170 | +0.5657 ± 0.0147 | 0.3267 ± 0.0088 | 0.7499 ± 0.0040 | 1000 |
| `fsrs_v7_sched_penalties` | +0.3852 ± 0.0169 | +0.5664 ± 0.0143 | 0.3269 ± 0.0089 | 0.7505 ± 0.0039 | 1000 |
| `sbd` | +0.3749 ± 0.0172 | +0.5594 ± 0.0149 | 0.3285 ± 0.0088 | 0.7462 ± 0.0041 | 1000 |
| `gru_sec(expertium)` | +0.3716 ± 0.0168 | +0.5577 ± 0.0145 | 0.3309 ± 0.0091 | 0.7509 ± 0.0040 | 1000 |
| `moving_avg` | +0.2293 ± 0.0221 | +0.4656 ± 0.0195 | 0.3334 ± 0.0097 | 0.7199 ± 0.0049 | 1000 |
| `fsrs_v7_default` | +0.3431 ± 0.0173 | +0.5423 ± 0.0144 | 0.3417 ± 0.0091 | 0.7347 ± 0.0040 | 1000 |
| `dash_mcm` | +0.2831 ± 0.0184 | +0.4927 ± 0.0185 | 0.3547 ± 0.0093 | 0.6625 ± 0.0060 | 1000 |
| `dash` | +0.2486 ± 0.0205 | +0.4809 ± 0.0195 | 0.3584 ± 0.0092 | 0.6498 ± 0.0061 | 1000 |
| `nn_17_sec(jarrett)` | +0.2919 ± 0.0170 | +0.4943 ± 0.0162 | 0.3630 ± 0.0096 | 0.6772 ± 0.0050 | 1000 |
| `avg` | +0.1415 ± 0.0219 | +0.3678 ± 0.0247 | 0.3768 ± 0.0103 | 0.5762 ± 0.0046 | 1000 |
| `dash_act_r` | +0.2154 ± 0.0234 | +0.4467 ± 0.0207 | 0.3919 ± 0.0102 | 0.5503 ± 0.0064 | 1000 |
| `fsrs_v6_recency` | +0.2796 ± 0.0209 | +0.5005 ± 0.0168 | 0.4047 ± 0.0117 | 0.6748 ± 0.0048 | 1000 |
| `fsrs_v6` | +0.2787 ± 0.0212 | +0.4978 ± 0.0168 | 0.4062 ± 0.0119 | 0.6741 ± 0.0048 | 1000 |
| `fsrs_v4_5` | +0.3078 ± 0.0201 | +0.5247 ± 0.0153 | 0.4118 ± 0.0118 | 0.7028 ± 0.0045 | 1000 |
| `act_r` | +0.0713 ± 0.0258 | +0.3468 ± 0.0259 | 0.4167 ± 0.0122 | 0.5053 ± 0.0059 | 1000 |
| `fsrs_v4` | +0.2681 ± 0.0228 | +0.5159 ± 0.0165 | 0.4638 ± 0.0145 | 0.6893 ± 0.0046 | 1000 |
| `fsrs_v5` | +0.1956 ± 0.0275 | +0.4869 ± 0.0179 | 0.4914 ± 0.0165 | 0.6639 ± 0.0049 | 1000 |
| `fsrs_v6_default` | +0.0486 ± 0.0381 | +0.4242 ± 0.0232 | 0.5021 ± 0.0197 | 0.6484 ± 0.0052 | 1000 |
| `fsrs_v3` | -0.0302 ± 0.0450 | +0.4128 ± 0.0240 | 0.6740 ± 0.0308 | 0.6295 ± 0.0058 | 1000 |
| `fsrs_v2` | +0.0182 ± 0.0398 | +0.4281 ± 0.0224 | 0.6858 ± 0.0279 | 0.6348 ± 0.0048 | 1000 |
| `hlr` | -0.1443 ± 0.0526 | +0.3703 ± 0.0283 | 0.7390 ± 0.0354 | 0.5986 ± 0.0059 | 1000 |
| `fsrs_v1` | -0.0934 ± 0.0494 | +0.3748 ± 0.0266 | 0.7660 ± 0.0341 | 0.5986 ± 0.0059 | 1000 |
| `ebisu_v2` | -0.3786 ± 0.0738 | +0.2845 ± 0.0361 | 0.7927 ± 0.0410 | 0.5876 ± 0.0067 | 1000 |
| `sm2_anki` | -0.2844 ± 0.0687 | +0.3028 ± 0.0336 | 0.8148 ± 0.0418 | 0.5737 ± 0.0070 | 1000 |
| `sm2_trainable` | -0.2675 ± 0.0608 | +0.3011 ± 0.0313 | 0.8578 ± 0.0424 | 0.5493 ± 0.0068 | 1000 |
| `transformer_sec(jarrett)` | -0.4429 ± 0.0777 | +0.2240 ± 0.0373 | 0.8592 ± 0.0443 | 0.5290 ± 0.0079 | 1000 |
| `sm2` | -0.3193 ± 0.0694 | +0.2923 ± 0.0310 | — | — | 1000 |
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
