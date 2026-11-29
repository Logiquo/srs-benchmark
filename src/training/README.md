# Pretraining Pipeline (`srs-train`)

Unified, config-driven pretraining pipeline (LitData streaming cache + PyTorch Lightning) for trainable spaced-repetition schedulers (`gru`, `lstm`, `nn_17`, `transformer`).

---

## Directory Layout

```text
src/training/
├── base.py           # TrainingSpec & TrainingRunConfig contracts
├── cli.py            # `srs-train` CLI entry point
├── config.py         # TOML loader (`load_training_config`)
├── litdata_cache.py  # Compact per-user LitData streaming cache builder
├── registry.py       # Trainer registry (`register_trainer`, `list_trainers`)
├── runner.py         # Unified Lightning training, checkpointing & weight export
├── gru/              # Reptile meta-learning trainer for GRU (expertium)
├── lstm/             # Reptile meta-learning trainer for LSTM (jarrett)
├── nn_17/            # Supervised Lightning module for NN-17 (jarrett)
└── transformer/      # Supervised Lightning module for Transformer (jarrett)

configs/training/
├── gru/{day,sec}.toml
├── lstm/{day,sec}.toml
├── nn_17/{day,sec}.toml
└── transformer/{day,sec}.toml
```

---

## CLI Usage (`srs-train`)

You can run via the installed entry point `srs-train` (or `python -m training.cli`).

### 1. List available trainable algorithm variants
```bash
srs-train --list
```

### 2. Train a model from a committed TOML config
```bash
# Supervised neural models (NN-17 / Transformer)
srs-train --config configs/training/nn_17/day.toml
srs-train --config configs/training/transformer/sec.toml

# Reptile meta-learning models (GRU / LSTM)
srs-train --config configs/training/gru/day.toml
srs-train --config configs/training/lstm/sec.toml
```

---

## How a Training Run Works

1. **Split validation**: Loads `train_split` and `val_split` from the TOML config (strictly disjoint from `configs/splits/eval.txt`).
2. **LitData cache**: Builds or reuses a compact streaming cache under `paths.litdata_dir` from `paths.processed_dir/user_<uid>.parquet`.
3. **Training & automatic resume**: Runs PyTorch Lightning on the configured `accelerator` / `devices` / `precision`. If `artifacts/trained/<run_name>/checkpoints/last.ckpt` already exists, training automatically resumes from it.
4. **Artifact export**: Saves all outputs to `artifacts/trained/<run_name>/`:
   - `weights.pt` — best-checkpoint model `state_dict` (ready for `srs-bench infer`)
   - `opt_weights.pt` — inner optimizer state (exported for Reptile models)
   - `config.toml` — exact copy of the TOML config
   - `meta.json` — `algo_name`, `family`, `mode`, `hyperparams`, `train_user_ids`, `val_user_ids`, `best_val_loss`, `git_commit`
   - `checkpoints/` & `logs/` — Lightning checkpoints and training logs

---

## Adding a New Trainable Algorithm

1. Create a folder `src/training/<my_algo>/` implementing your Lightning `LightningModule` (and any model-specific data/loss logic).
2. Register a `TrainingSpec` via `register_trainer(...)` and add the lazy import entry to `src/training/registry.py`.
3. Add committed configs under `configs/training/<my_algo>/{day,sec}.toml`.
4. Verify registration with `srs-train --list` and run `srs-train --config configs/training/<my_algo>/day.toml`.
