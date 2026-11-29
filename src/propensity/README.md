# Propensity Models (`srs-propensity`)

Causal logging-policy estimators $\hat{\pi}_\theta(\Delta_i \mid H_{i-1})$ for the strictly proper **IPS-EQS** scheduling metric (`IPSSchedulingMetric`).

Each model is **self-contained** in its own subfolder (`resmlp/`, `mdn/`, `lgbm/`) with zero shared ML feature or model code. Every model trains once on continuous `sec` elapsed times $[1\text{s}, 3650\text{d}]$ and serves both `sec` (continuous log-PDF) and `day` (closed-form CDF projection to integer-day log-PMF).

---

## Directory Layout

```text
src/propensity/
├── base.py / bins.py / cli.py / config.py / registry.py / runner.py / sanity.py
├── resmlp/          # resmlp_hist: Pre-Norm ResMLP over 128 log-spaced bins
├── mdn/             # mdn: continuous truncated 12-component Log-Normal MDN
└── lgbm/            # lgbm_hist: CPU LightGBM GBDT over 40 log-spaced bins

configs/propensity/
├── resmlp/default.toml
├── mdn/default.toml
└── lgbm/default.toml
```

> **Optional dependency for `lgbm_hist`:** install with `uv sync --extra lgbm` (or `pip install lightgbm`).

---

## CLI Usage (`srs-propensity`)

You can run via the installed entry point `srs-propensity` (or `python -m propensity.cli`).

### 1. List registered propensity models
```bash
srs-propensity --list
```

### 2. Train a propensity model
```bash
srs-propensity train --config configs/propensity/resmlp/default.toml
srs-propensity train --config configs/propensity/mdn/default.toml
srs-propensity train --config configs/propensity/lgbm/default.toml
```
- Enforces pairwise disjointness across `train_split`, `val_split`, and `eval_split`.
- Saves artifacts to `artifacts/propensity/runs/<run_name>/`:
  - `weights.pt` (or `weights.json` for LightGBM)
  - `config.toml` (exact copy of the run config)
  - `meta.json` (hyperparams, user splits, `best_val_sec_nll`, `git_commit`)

### 3. Cache per-user log-densities for evaluation
The same trained checkpoint serves both `day` and `sec` modes:
```bash
srs-propensity infer --config configs/propensity/resmlp/default.toml --mode day --split eval
srs-propensity infer --config configs/propensity/resmlp/default.toml --mode sec --split eval
```
- Writes atomic per-user parquets to `artifacts/propensity/<mode>/<split>/<run_name>/user_<uid>.parquet` (`review_idx`, `log_pi`, `cdf_lo`, `cdf_hi`).
- Automatically resumes and skips already-cached users unless `--overwrite` is passed.

### 4. Run the 6 anti-cheating & calibration sanity gates
```bash
# Gates 1-5 (split isolation, 4-part causality + current-Delta_i isolation,
# distribution normalization, synthetic oracle properness, out-of-sample NLL/PIT/ESS)
srs-propensity check --config configs/propensity/resmlp/default.toml --mode day
srs-propensity check --config configs/propensity/resmlp/default.toml --mode sec

# Also run Gate 6 (cross-propensity algorithm ranking Spearman rho / Kendall tau)
# after running `srs-bench eval --propensity` for both runs:
srs-propensity check --config configs/propensity/resmlp/default.toml --mode day --compare mdn
```
Exits with code `0` iff all checked gates pass.

---

## Using with `srs-bench eval`

Once per-user propensities are cached via `srs-propensity infer`, pass `--propensity <run_name>` to `srs-bench eval`:

```bash
srs-bench eval --split eval --mode day --horizon 180 --propensity resmlp_hist
srs-bench eval --split eval --mode sec --horizon 180 --propensity mdn

# Full-log evaluation (no 180-day follow-up truncation needed for IPS-EQS):
srs-bench eval --split eval --mode day --horizon 0 --propensity resmlp_hist --clip-max 20
```

Results are written to `artifacts/results/<mode>/<split>/summary_h<horizon>_<run_name>.json` alongside `scheduling` (FLM), `log_loss`, and `auc`.

---

## Adding a New Propensity Model

1. Create a self-contained folder `src/propensity/<my_model>/` implementing:
   - A policy class conforming to `BaseLoggingPolicy` (`predict_log_density`, `eval_log_density_grid`, `save`, `load`).
   - A `train_fn(cfg: PropensityRunConfig, hp: dict[str, Any]) -> tuple[policy, metrics]`.
   - `register_propensity(PropensitySpec(...))`.
2. Add `"<my_model>": "propensity.<my_model>"` to `_BUILTIN_MODULES` in `src/propensity/registry.py`.
3. Add a committed TOML config under `configs/propensity/<my_model>/default.toml`.
4. Verify with `pytest tests/test_propensity_sanity.py` and `srs-propensity check`.
