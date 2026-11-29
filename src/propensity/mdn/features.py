from __future__ import annotations

import math

import numba as nb
import numpy as np
import pandas as pd

from benchmark.config import Mode

SECONDS_PER_DAY = 86400.0

FEATURE_NAMES: tuple[str, ...] = (
    # --- Strictly causal card-level raw history (20) ---
    "log1p_reps",
    "log1p_lapses",
    "lapse_rate",
    "log1p_consec_pass",
    "last_r1",
    "last_r2",
    "last_r3",
    "last_r4",
    "prev2_rating_norm",
    "log1p_last_es_sec",
    "log1p_prev2_es_sec",
    "log1p_last_ed_days",
    "log1p_prev2_ed_days",
    "log1p_card_age_days",
    "log1p_same_day_cnt",
    "prev_state_norm",
    "prev_is_learning",
    "log1p_last_dur_sec",
    # --- Strictly causal user-level policy EMAs (12) ---
    "pred_log_dt_day",
    "u_ema_r1",
    "u_ema_r2",
    "u_ema_r3",
    "u_ema_r4",
    "u_ema_abs_err_day",
    "u_ema_ov_day",
    "u_log_ed_mean",
    "u_log_ed_var",
    "log1p_u_n_day",
    "u_ema_sameday_rate",
    "u_ema_log_es_sameday",
    # --- Strictly causal deck-level policy EMAs (4) ---
    "d_ema_err_day",
    "d_ema_log_ed",
    "d_ema_sameday_rate",
    "log1p_d_n",
)

N_FEATURES = len(FEATURE_NAMES)


@nb.njit(cache=True)
def _clip(x: float, lo: float, hi: float) -> float:
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


@nb.njit(cache=True)
def _extract_features_nb(
    card_idx: np.ndarray,
    n_cards: int,
    deck_idx: np.ndarray,
    n_decks: int,
    day_offset: np.ndarray,
    elapsed_days: np.ndarray,
    elapsed_seconds: np.ndarray,
    rating: np.ndarray,
    state: np.ndarray,
    duration: np.ndarray,
    mode_code: int,  # 0 = day, 1 = sec, 2 = emit_mask
    emit_mask: np.ndarray,
    max_interval_days: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(card_idx)
    out_idx = np.empty(n, dtype=np.int32)
    out_x = np.empty((n, N_FEATURES), dtype=np.float32)
    out_dt = np.empty(n, dtype=np.float64)
    pos = 0

    seen = np.zeros(n_cards, dtype=np.int8)
    c_reps = np.zeros(n_cards, dtype=np.int32)
    c_lapses = np.zeros(n_cards, dtype=np.int32)
    c_consec = np.zeros(n_cards, dtype=np.int32)
    c_last_r = np.zeros(n_cards, dtype=np.int8)
    c_prev2_r = np.zeros(n_cards, dtype=np.int8)
    c_last_es = np.zeros(n_cards, dtype=np.float64)
    c_prev2_es = np.zeros(n_cards, dtype=np.float64)
    c_last_ed = np.zeros(n_cards, dtype=np.float64)
    c_prev2_ed = np.zeros(n_cards, dtype=np.float64)
    c_first_day = np.zeros(n_cards, dtype=np.float64)
    c_last_day = np.zeros(n_cards, dtype=np.float64)
    c_same_day = np.zeros(n_cards, dtype=np.int32)
    c_prev_state = np.zeros(n_cards, dtype=np.int8)
    c_last_dur = np.zeros(n_cards, dtype=np.float64)
    c_day_revs = np.zeros(n_cards, dtype=np.int32)
    c_last_was_sd = np.zeros(n_cards, dtype=np.int8)

    # Strictly causal user-level EMAs (updated ONLY after emitting row i)
    u_n_day = 0
    u_ema_r = np.array([-0.7, 0.2, 0.7, 1.0], dtype=np.float64)
    u_ema_first = 0.0
    u_ema_abs_err = 0.5
    u_ema_ov = 0.25
    u_log_ed = 1.5
    u_log_ed_sq = 3.0

    u_n_sec = 0
    u_ema_sd_rate = 0.25
    u_ema_log_es_sd = math.log(600.0)  # ~10 min default learning step

    # Strictly causal deck-level EMAs
    d_n = np.zeros(n_decks, dtype=np.int32)
    d_ema_err = np.zeros(n_decks, dtype=np.float64)
    d_ema_log_ed = np.full(n_decks, 1.5, dtype=np.float64)
    d_ema_sd_rate = np.full(n_decks, 0.25, dtype=np.float64)

    for i in range(n):
        c = card_idx[i]
        dk = deck_idx[i]
        ed = float(elapsed_days[i])
        es = float(elapsed_seconds[i])
        rat = int(rating[i])
        st = int(state[i])
        dur = float(duration[i])
        day = float(day_offset[i])

        is_first = seen[c] == 0
        dt_sec_days = es / SECONDS_PER_DAY if es > 0.0 else -1.0

        if mode_code == 0:
            should_emit = (not is_first) and (ed >= 1.0) and (ed <= max_interval_days)
            emit_dt = ed
        elif mode_code == 1:
            should_emit = (not is_first) and (es > 0.0) and (dt_sec_days <= max_interval_days)
            emit_dt = dt_sec_days
        else:
            should_emit = emit_mask[i] != 0
            emit_dt = dt_sec_days if dt_sec_days > 0.0 else ed

        lr = int(c_last_r[c])
        lr_idx = 0 if lr <= 1 else (3 if lr >= 4 else lr - 1)
        if c_day_revs[c] > 0 and c_last_ed[c] >= 1.0:
            pred_log_dt = math.log(c_last_ed[c]) + u_ema_r[lr_idx]
        else:
            pred_log_dt = u_ema_first

        if should_emit:
            out_idx[pos] = i
            out_dt[pos] = emit_dt

            # Card-level strictly past features (20)
            out_x[pos, 0] = math.log1p(c_reps[c])
            out_x[pos, 1] = math.log1p(c_lapses[c])
            out_x[pos, 2] = c_lapses[c] / max(c_reps[c], 1)
            out_x[pos, 3] = math.log1p(c_consec[c])
            out_x[pos, 4] = 1.0 if lr == 1 else 0.0
            out_x[pos, 5] = 1.0 if lr == 2 else 0.0
            out_x[pos, 6] = 1.0 if lr == 3 else 0.0
            out_x[pos, 7] = 1.0 if lr == 4 else 0.0
            out_x[pos, 8] = c_prev2_r[c] / 4.0
            out_x[pos, 9] = math.log1p(max(c_last_es[c], 0.0))
            out_x[pos, 10] = math.log1p(max(c_prev2_es[c], 0.0))
            out_x[pos, 11] = math.log1p(max(c_last_ed[c], 0.0))
            out_x[pos, 12] = math.log1p(max(c_prev2_ed[c], 0.0))
            out_x[pos, 13] = math.log1p(max(c_last_day[c] - c_first_day[c], 0.0))
            out_x[pos, 14] = math.log1p(c_same_day[c])
            out_x[pos, 15] = c_prev_state[c] / 3.0
            out_x[pos, 16] = 1.0 if (c_prev_state[c] == 1 or c_prev_state[c] == 3) else 0.0
            out_x[pos, 17] = math.log1p(max(c_last_dur[c], 0.0) / 1000.0)

            # User-level strictly past EMAs (12)
            out_x[pos, 18] = pred_log_dt
            out_x[pos, 19] = u_ema_r[0]
            out_x[pos, 20] = u_ema_r[1]
            out_x[pos, 21] = u_ema_r[2]
            out_x[pos, 22] = u_ema_r[3]
            out_x[pos, 23] = u_ema_abs_err
            out_x[pos, 24] = u_ema_ov
            out_x[pos, 25] = u_log_ed
            out_x[pos, 26] = max(u_log_ed_sq - u_log_ed * u_log_ed, 0.0)
            out_x[pos, 27] = math.log1p(u_n_day)
            out_x[pos, 28] = u_ema_sd_rate
            out_x[pos, 29] = u_ema_log_es_sd

            # Deck-level strictly past EMAs (4)
            out_x[pos, 30] = d_ema_err[dk]
            out_x[pos, 31] = d_ema_log_ed[dk]
            out_x[pos, 32] = d_ema_sd_rate[dk]
            out_x[pos, 33] = math.log1p(d_n[dk])

            pos += 1

        # === Strictly causal state updates AFTER emitting row i ===
        if not is_first:
            is_sameday = 1.0 if (ed < 1.0 and es > 0.0) else 0.0
            if es > 0.0 or ed >= 1.0:
                af_s = 1.0 / (u_n_sec + 1) if u_n_sec < 20 else 0.05
                u_ema_sd_rate = (1.0 - af_s) * u_ema_sd_rate + af_s * is_sameday
                if is_sameday > 0.5:
                    log_es_cl = _clip(math.log(max(es, 1.0)), 0.0, math.log(SECONDS_PER_DAY))
                    u_ema_log_es_sd = (1.0 - af_s) * u_ema_log_es_sd + af_s * log_es_cl
                u_n_sec += 1

                ad_s = 1.0 / (d_n[dk] + 1) if d_n[dk] < 10 else 0.05
                d_ema_sd_rate[dk] = (1.0 - ad_s) * d_ema_sd_rate[dk] + ad_s * is_sameday

            if ed >= 1.0 and ed <= max_interval_days:
                log_ed = math.log(ed)
                err = _clip(log_ed - pred_log_dt, -4.0, 4.0)
                af = 1.0 / (u_n_day + 1) if u_n_day < 20 else 0.05
                aslow = 1.0 / (u_n_day + 1) if u_n_day < 100 else 0.01

                if c_day_revs[c] > 0 and c_last_ed[c] >= 1.0:
                    ratio = _clip(log_ed - math.log(c_last_ed[c]), -3.0, 3.0)
                    u_ema_r[lr_idx] = (1.0 - af) * u_ema_r[lr_idx] + af * ratio
                else:
                    u_ema_first = (1.0 - af) * u_ema_first + af * _clip(log_ed, 0.0, 6.0)

                u_ema_abs_err = (1.0 - af) * u_ema_abs_err + af * abs(err)
                u_ema_ov = (1.0 - af) * u_ema_ov + af * (1.0 if err > 0.4 else 0.0)
                u_log_ed = (1.0 - aslow) * u_log_ed + aslow * log_ed
                u_log_ed_sq = (1.0 - aslow) * u_log_ed_sq + aslow * (log_ed * log_ed)
                u_n_day += 1

                ad = 1.0 / (d_n[dk] + 1) if d_n[dk] < 10 else 0.05
                d_ema_err[dk] = (1.0 - ad) * d_ema_err[dk] + ad * err
                d_ema_log_ed[dk] = (1.0 - ad) * d_ema_log_ed[dk] + ad * log_ed
                d_n[dk] += 1

        # Update card state
        if is_first:
            seen[c] = 1
            c_first_day[c] = day
            c_last_day[c] = day
            c_same_day[c] = 0
            c_last_was_sd[c] = 0
        else:
            if day == c_last_day[c]:
                c_same_day[c] += 1
                c_last_was_sd[c] = 1
            else:
                c_same_day[c] = 0
                c_last_day[c] = day
                c_last_was_sd[c] = 0

            obs_es = es if es > 0.0 else (ed * SECONDS_PER_DAY if ed > 0.0 else 0.0)
            if obs_es > 0.0:
                c_prev2_es[c] = c_last_es[c]
                c_last_es[c] = obs_es

            if ed >= 1.0:
                c_prev2_ed[c] = c_last_ed[c]
                c_last_ed[c] = ed
                c_day_revs[c] += 1

        c_reps[c] += 1
        if rat == 1:
            c_lapses[c] += 1
            c_consec[c] = 0
        else:
            c_consec[c] += 1
        c_prev2_r[c] = c_last_r[c]
        c_last_r[c] = rat
        c_prev_state[c] = st
        c_last_dur[c] = dur

    return out_idx[:pos], out_x[:pos], out_dt[:pos]


def _prepare_arrays(revlogs: pd.DataFrame) -> tuple[np.ndarray, int, np.ndarray, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    c_codes, c_uniques = pd.factorize(revlogs["card_id"], sort=False)
    d_codes, d_uniques = pd.factorize(revlogs["deck_id"], sort=False)
    card_idx = np.asarray(c_codes, dtype=np.int32)
    deck_idx = np.asarray(d_codes, dtype=np.int32)
    n_cards = max(len(c_uniques), 1)
    n_decks = max(len(d_uniques), 1)
    day_offset = revlogs["day_offset"].to_numpy(dtype=np.float64)
    elapsed_days = revlogs["elapsed_days"].to_numpy(dtype=np.float64)
    elapsed_seconds = revlogs["elapsed_seconds"].to_numpy(dtype=np.float64)
    rating = revlogs["rating"].to_numpy(dtype=np.int32)
    state = revlogs["state"].to_numpy(dtype=np.int32)
    duration = revlogs["duration"].to_numpy(dtype=np.float64)
    return card_idx, n_cards, deck_idx, n_decks, day_offset, elapsed_days, elapsed_seconds, rating, state, duration


def extract_features(
    revlogs: pd.DataFrame,
    *,
    mode: Mode = "sec",
    max_interval_days: int = 3650,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract strictly causal Pure-Raw features for a single user.

    Returns ``(review_idx, X, delta_t_days)`` where:
    - ``review_idx``: int32 row indices into ``revlogs``
    - ``X``: float32 array of shape ``(M, N_FEATURES)``
    - ``delta_t_days``: float64 observed elapsed time in days
    """
    if revlogs.empty:
        return (
            np.empty(0, dtype=np.int32),
            np.empty((0, N_FEATURES), dtype=np.float32),
            np.empty(0, dtype=np.float64),
        )
    if mode == "day":
        mode_code = 0
    elif mode == "sec":
        mode_code = 1
    else:
        raise ValueError(f"Unsupported mode: {mode!r}")

    arrays = _prepare_arrays(revlogs)
    dummy_mask = np.empty(0, dtype=np.int8)
    return _extract_features_nb(*arrays, mode_code, dummy_mask, float(max_interval_days))


def extract_features_at_indices(
    revlogs: pd.DataFrame,
    review_indices: np.ndarray,
    *,
    max_interval_days: int = 3650,
) -> np.ndarray:
    """Extract strictly causal Pure-Raw features at exact ``review_indices``.

    Used by ``eval_log_density_grid`` so row selection does not depend on
    ``elapsed_days[i]`` or ``elapsed_seconds[i]``.
    """
    req = np.asarray(review_indices, dtype=np.int32)
    if len(req) == 0:
        return np.empty((0, N_FEATURES), dtype=np.float32)
    if revlogs.empty:
        raise ValueError("Cannot extract indices from empty revlogs")

    n = len(revlogs)
    if np.any(req < 0) or np.any(req >= n):
        raise IndexError(f"review_indices out of bounds for revlogs of length {n}")

    emit_mask = np.zeros(n, dtype=np.int8)
    emit_mask[req] = 1
    arrays = _prepare_arrays(revlogs)
    out_idx, out_x, _ = _extract_features_nb(*arrays, 2, emit_mask, float(max_interval_days))
    # Map back to the exact order of review_indices (handles unsorted or duplicate requests)
    pos = np.searchsorted(out_idx, req)
    return out_x[pos]
