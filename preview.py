"""Exclusion / re-admission preview module (preview.py).
Re-aggregates saved client updates of one round with or without target clients and evaluates the
counterfactual model at decision time, without retraining, conforming to contract.py.

Two directions:
  - exclusion preview: an active center leaves the current global model (preview_exclusion)
  - re-admission preview: a quarantined (shadow) center rejoins it (preview_readmission)

What the console should present: the direction of balanced accuracy and the ranking of centers.
Per-class amounts are not reliable enough to be promised (see docs/experiments, RQ3).
"""

import json
from functools import lru_cache

import numpy as np

import contract
import engine
from contract import N_CLIENTS, N_CLASSES, CLASS_NAMES, load_update, load_features

# Real Fed-ISIC2019 center training dataset sample counts (Center 0 to 5); fallback when meta has none
DEFAULT_CLIENT_SIZES = [9930, 3163, 2691, 1807, 655, 351]

# Balanced-accuracy changes smaller than this are reported as "no clear change" (0.5 points)
DIRECTION_EPS = 0.005
# Re-admission gain in balanced accuracy at or above which a quarantine decision is flagged as stale.
# Single-run preview noise on balanced accuracy is ~0.004-0.013 (docs/experiments, 20 seeds), so a
# smaller gain is not distinguishable from seed noise.
STALE_BAL_GAIN = 0.01

LOW_CONFIDENCE_CLASSES = ["DF", "SCC", "AK"]


def evaluate_linear_model(W, X, y):
    """Evaluate a linear head W (FEAT_DIM + 1, N_CLASSES; last row is bias) on X, y.
    Same convention as engine.class_recall: a class absent from y gets NaN and is skipped in the mean."""
    preds = np.argmax(X @ W[:-1, :] + W[-1, :], axis=1)
    recalls = np.full(N_CLASSES, np.nan)
    for c in range(N_CLASSES):
        mask = y == c
        if mask.any():
            recalls[c] = float(np.mean(preds[mask] == c))
    return recalls, float(np.nanmean(recalls))


def aggregate_updates(updates, sizes=None, rule="fedavg"):
    """Aggregate client weight matrices with the engine's own rule, so a re-aggregation of all
    participating updates reproduces the engine's global model (same Trimmed beta, same Krum f)."""
    if not updates:
        raise ValueError("Updates list cannot be empty")
    if rule not in engine.AGG:
        raise ValueError(f"Unknown aggregation rule '{rule}', expected one of {sorted(engine.AGG)}")
    if len(updates) == 1:
        return updates[0]
    if sizes is None or len(sizes) != len(updates):
        sizes = [1] * len(updates)
    new_global, _info = engine.AGG[rule](updates, list(sizes))
    return new_global


# ---------- Evaluation set ----------
def _test_files():
    return [contract.FEATURES_DIR / f"center_{k}_test.npz" for k in range(N_CLIENTS)]


@lru_cache(maxsize=4)
def _cached_eval_set(key):
    X, y = zip(*(load_features(k, "test") for k in range(N_CLIENTS)))
    return np.concatenate(X), np.concatenate(y)


def load_eval_set():
    """Global test set used to score the counterfactual models: the concatenation of all six centers'
    test splits in center order, exactly as engine.run builds (Xg, yg). If the team ever filters the test
    set (e.g. drops duplicate rows), the same filter must be applied here; test_preview_matches_engine
    fails otherwise. Returns (X, y), or None if any test file is missing."""
    files = _test_files()
    if not all(p.exists() for p in files):
        return None
    key = tuple((str(p.resolve()), p.stat().st_mtime_ns) for p in files)
    return _cached_eval_set(key)


# ---------- Round loading ----------
def _load_round(run_id, round_t):
    """Returns (round_json or None, {k: W_k} for every saved update in this round)."""
    round_file = contract.RUNS_DIR / run_id / f"round_{round_t}.json"
    round_json = None
    if round_file.exists():
        try:
            round_json = json.loads(round_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            round_json = None
    saved = {}
    for k in range(N_CLIENTS):
        try:
            saved[k] = load_update(run_id, round_t, k)
        except FileNotFoundError:
            pass
    return round_json, saved


def shadow_clients_of(round_json):
    """Quarantined (shadow) centers of a round: from meta, or from the per-client 'shadow' flag."""
    if not round_json:
        return []
    meta_shadow = round_json.get("meta", {}).get("shadow_clients") or []
    flagged = [int(k) for k, c in round_json.get("clients", {}).items() if c.get("shadow")]
    return sorted(set(int(k) for k in meta_shadow) | set(flagged))


def _as_list(clients):
    if isinstance(clients, (int, np.integer)):
        return [int(clients)]
    return [int(k) for k in clients]


def _direction(delta):
    if delta > DIRECTION_EPS:
        return "up"
    if delta < -DIRECTION_EPS:
        return "down"
    return "flat"


# ---------- Core counterfactual ----------
def _counterfactual(round_json, saved, removed, rule, all_sizes, eval_set):
    """Scores the 'full' model (base coalition) and the 'preview' model (base minus removed).
    Base coalition = centers with a saved update, minus shadow centers that are not being removed:
    a shadow center is not part of the current global model, unless the question is about it."""
    shadow = set(shadow_clients_of(round_json))
    base = [k for k in sorted(saved) if k not in shadow or k in removed]
    kept = [k for k in base if k not in removed]

    W_full = aggregate_updates([saved[k] for k in base], [all_sizes[k] for k in base], rule)
    W_prev = aggregate_updates([saved[k] for k in kept], [all_sizes[k] for k in kept], rule) if kept else None

    if eval_set is not None:
        X_eval, y_eval = eval_set
        full_recalls, full_bal = evaluate_linear_model(W_full, X_eval, y_eval)
        if W_prev is None:          # every center removed: there is no model, recall is 0 everywhere
            prev_recalls, prev_bal = np.zeros(N_CLASSES), 0.0
        else:
            prev_recalls, prev_bal = evaluate_linear_model(W_prev, X_eval, y_eval)
        return base, kept, full_recalls, full_bal, prev_recalls, prev_bal

    # Fallback without test features: rough estimate from the round telemetry (flagged in the result)
    if round_json is not None:
        full_recalls = np.array(round_json.get("global_class_recall", [0.5] * N_CLASSES), dtype=float)
    else:
        full_recalls = np.full(N_CLASSES, 0.5)
    full_bal = float(np.nanmean(full_recalls))
    if not kept:
        prev_recalls = np.zeros(N_CLASSES)
    else:
        penalty = np.zeros(N_CLASSES)
        for k in removed:
            c_rec = (round_json or {}).get("clients", {}).get(str(k), {}).get("class_recall", full_recalls)
            c_rec = np.nan_to_num(np.array(c_rec, dtype=float), nan=0.0)
            penalty += np.maximum(0, c_rec - full_recalls) * 0.35
        if len(removed) > 1:
            penalty += len(removed) / N_CLIENTS * 0.15
        prev_recalls = np.clip(full_recalls - penalty, 0.01, 1.0)
    prev_bal = float(np.nanmean(prev_recalls))
    return base, kept, full_recalls, full_bal, prev_recalls, prev_bal


def _resolve_sizes(round_json, client_sizes):
    if client_sizes is None and round_json is not None:
        client_sizes = round_json.get("meta", {}).get("client_sizes")
    return list(client_sizes) if client_sizes is not None else list(DEFAULT_CLIENT_SIZES)


def _exclusion_explanation(n_kept, bal_delta):
    if n_kept == 0:
        return "Tüm merkezler dışlandığı için model oluşmadı; dengeli doğruluk %0'a düşer."
    d = _direction(bal_delta)
    pts = f"{bal_delta * 100:+.1f} puan"
    if d == "up":
        return f"Dışlanırsa dengeli doğruluk ARTAR ({pts})."
    if d == "down":
        return f"Dışlanırsa dengeli doğruluk DÜŞER ({pts})."
    return f"Dışlanırsa dengeli doğrulukta belirgin bir değişiklik yok ({pts})."


def preview_exclusion(run_id, round_t, excluded_clients, rule="fedavg", client_sizes=None):
    """Counterfactual preview of removing one or more centers from round_t's global model.

    full_*    : base coalition (centers in the current global model; a shadow center only if targeted)
    preview_* : base coalition without excluded_clients
    For a shadow target this is the reverse question; full - preview is then the re-admission gain
    (see preview_readmission, scripts/lifecycle_sim.py).
    """
    excluded_list = _as_list(excluded_clients)
    round_json, saved = _load_round(run_id, round_t)
    if not saved:
        raise FileNotFoundError(f"No updates found for run '{run_id}', round {round_t}")
    all_sizes = _resolve_sizes(round_json, client_sizes)
    eval_set = load_eval_set()

    base, kept, full_recalls, full_bal, prev_recalls, prev_bal = _counterfactual(
        round_json, saved, set(excluded_list), rule, all_sizes, eval_set)

    delta_recalls = prev_recalls - full_recalls
    class_costs = -delta_recalls          # positive = recall lost when excluded
    bal_acc_delta = prev_bal - full_bal

    worst_idx = int(np.nanargmin(delta_recalls)) if not np.all(np.isnan(delta_recalls)) else 0
    best_idx = int(np.nanargmax(delta_recalls)) if not np.all(np.isnan(delta_recalls)) else 0

    return {
        "run_id": run_id,
        "round": round_t,
        "excluded_clients": excluded_list,
        "missing_clients": [k for k in excluded_list if k not in saved],
        "base_clients": base,
        "kept_clients": kept,
        "rule": rule,
        "client_sizes": all_sizes,
        "has_real_features": eval_set is not None,
        "full_recalls": full_recalls.tolist(),
        "preview_recalls": prev_recalls.tolist(),
        "delta_recalls": delta_recalls.tolist(),
        "class_costs": class_costs.tolist(),
        "full_balanced_acc": full_bal,
        "preview_balanced_acc": prev_bal,
        "bal_acc_delta": bal_acc_delta,
        "bal_acc_direction": _direction(bal_acc_delta) if kept else "down",
        "explanation": _exclusion_explanation(len(kept), bal_acc_delta),
        "worst_class": CLASS_NAMES[worst_idx],
        "worst_delta": float(delta_recalls[worst_idx]),
        "best_class": CLASS_NAMES[best_idx],
        "best_delta": float(delta_recalls[best_idx]),
        "class_names": CLASS_NAMES,
        "low_confidence_classes": LOW_CONFIDENCE_CLASSES,
    }


def preview_readmission(run_id, round_t, shadow_targets, rule="fedavg", client_sizes=None):
    """Reverse preview for quarantined (shadow) centers: what changes if they rejoin the global model.
    gain = full - preview (re-admitted model minus current quarantined model); positive = gained.
    Sets 'stale' when the balanced-accuracy gain reaches STALE_BAL_GAIN, i.e. the evidence now points
    against keeping the quarantine."""
    targets = _as_list(shadow_targets)
    round_json, _ = _load_round(run_id, round_t)
    shadow = set(shadow_clients_of(round_json))
    not_shadow = [k for k in targets if k not in shadow]
    if not_shadow:
        raise ValueError(f"Centers {not_shadow} are not quarantined (shadow) in run '{run_id}', round {round_t}")

    res = preview_exclusion(run_id, round_t, targets, rule=rule, client_sizes=client_sizes)
    if res["missing_clients"]:
        raise FileNotFoundError(f"No shadow update saved for centers {res['missing_clients']} in round {round_t}")

    current = np.array(res["preview_recalls"], dtype=float)
    readmitted = np.array(res["full_recalls"], dtype=float)
    bal_gain = res["full_balanced_acc"] - res["preview_balanced_acc"]
    direction = _direction(bal_gain)
    pts = f"{bal_gain * 100:+.1f} puan"
    if direction == "up":
        expl = f"Geri alınırsa dengeli doğruluk ARTAR ({pts})."
    elif direction == "down":
        expl = f"Geri alınırsa dengeli doğruluk DÜŞER ({pts})."
    else:
        expl = f"Geri alınırsa dengeli doğrulukta belirgin bir değişiklik yok ({pts})."

    res.update({
        "shadow_targets": targets,
        "current_recalls": current.tolist(),
        "readmitted_recalls": readmitted.tolist(),
        "gain_recalls": (readmitted - current).tolist(),
        "current_balanced_acc": res["preview_balanced_acc"],
        "readmitted_balanced_acc": res["full_balanced_acc"],
        "bal_acc_gain": bal_gain,
        "gain_direction": direction,
        "stale": bool(bal_gain >= STALE_BAL_GAIN),
        "explanation": expl,
    })
    return res


def rank_centers(run_id, round_t, rule="fedavg", client_sizes=None, mode="exclusion"):
    """Ranks centers by the balanced-accuracy change of a single-center preview.
    mode='exclusion'  : every active center, delta = bal(without k) - bal(current); highest = best to remove
    mode='readmission': every shadow center, delta = bal(with k) - bal(current); highest = best to re-admit
    Returns a list of {"client", "bal_delta", "direction"} sorted by bal_delta, highest first."""
    round_json, saved = _load_round(run_id, round_t)
    if not saved:
        raise FileNotFoundError(f"No updates found for run '{run_id}', round {round_t}")
    all_sizes = _resolve_sizes(round_json, client_sizes)
    eval_set = load_eval_set()
    shadow = set(shadow_clients_of(round_json))
    if mode == "exclusion":
        candidates = [k for k in sorted(saved) if k not in shadow]
    elif mode == "readmission":
        candidates = [k for k in sorted(saved) if k in shadow]
    else:
        raise ValueError(f"mode must be 'exclusion' or 'readmission', got {mode!r}")

    rows = []
    for k in candidates:
        _, kept, _, full_bal, _, prev_bal = _counterfactual(round_json, saved, {k}, rule, all_sizes, eval_set)
        delta = (prev_bal - full_bal) if mode == "exclusion" else (full_bal - prev_bal)
        if mode == "exclusion" and not kept:
            delta = -full_bal
        rows.append({"client": k, "bal_delta": float(delta), "direction": _direction(delta)})
    return sorted(rows, key=lambda r: r["bal_delta"], reverse=True)
