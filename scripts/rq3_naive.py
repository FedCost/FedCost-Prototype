"""RQ3 naive predictor benchmark (scripts/rq3_naive.py).

Compares the one-round exclusion preview against naive predictors of the true
leave-one-out (LOO) retraining exclusion cost across 20 seeds, 6 centers, and
8 Fed-ISIC2019 classes, plus rare-class slices DF (class 5) and VASC (class 6).

Sign convention (verified against preview.py and reference/coalition_recall_seeds.npy):
  cost[k, c] = recall_full[c] - recall_without_k[c]
  Positive values mean excluding center k reduces class-c recall (harmful exclusion);
  negative values mean excluding center k increases class-c recall.

Predictors evaluated:
  - N1_zero:       cost = 0 everywhere.
  - N2_class_mean: per-class mean retrain cost across all 6 centers, fitted
                   leave-one-seed-out (LOSO) on the other 19 seeds.
  - N3_center_size: cost proportional to center k's share of class-c training
                   samples p_{k,c} = n_{k,c} / sum_j n_{j,c} (counts from
                   features/center_k_train.npz), scalar scale alpha fitted LOSO
                   via ordinary least squares through the origin.
  - N4_preview_r1: one-round exclusion preview at round 1 (index 0).
  - N4_preview_r15: one-round exclusion preview at final round 15 (index 14).

Diagnostic sensitivity variants also saved:
  - N3_center_size_l1:       same p_{k,c}, scalar scale fitted LOSO by L1 (MAE) minimization.
  - N3_center_size_perclass: oracle per-class LOSO scales alpha_c * p_{k,c} (uses 19-seed
                             per-class retrain ground truth on the same 6-center split).
  - N4_preview_r15_scaled:   preview at round 15 multiplied by LOSO OLS scalar beta.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import pearsonr, spearmanr, ttest_rel, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from contract import CLASS_NAMES, N_CLASSES, N_CLIENTS


def load_class_counts(features_dir: Path) -> np.ndarray:
    """Return (N_CLIENTS, N_CLASSES) integer training sample counts."""
    counts = np.zeros((N_CLIENTS, N_CLASSES), dtype=np.int64)
    for k in range(N_CLIENTS):
        npz_path = features_dir / f"center_{k}_train.npz"
        with np.load(npz_path) as data:
            y = data["y"]
        counts[k] = np.bincount(y, minlength=N_CLASSES)
    return counts


def fit_l1_scale(x: np.ndarray, y: np.ndarray) -> float:
    """Exact L1 (MAE) scalar slope minimizing sum |y - a * x| via weighted median."""
    mask = np.abs(x) > 1e-12
    x_nz = x[mask].ravel()
    y_nz = y[mask].ravel()
    if x_nz.size == 0:
        return 0.0
    ratios = y_nz / x_nz
    weights = np.abs(x_nz)
    order = np.argsort(ratios, kind="mergesort")
    ratios_sorted = ratios[order]
    weights_sorted = weights[order]
    cum_weights = np.cumsum(weights_sorted)
    cutoff = 0.5 * np.sum(weights_sorted)
    idx = int(np.searchsorted(cum_weights, cutoff, side="left"))
    idx = min(max(idx, 0), len(ratios_sorted) - 1)
    # Refine with bounded scalar check around weighted median for tie safety
    res = minimize_scalar(
        lambda a: float(np.mean(np.abs(y - a * x))),
        bounds=(float(ratios_sorted[0]) - 0.1, float(ratios_sorted[-1]) + 0.1),
        method="bounded",
    )
    a_med = float(ratios_sorted[idx])
    mae_med = float(np.mean(np.abs(y - a_med * x)))
    mae_opt = float(np.mean(np.abs(y - float(res.x) * x)))
    return a_med if mae_med <= mae_opt + 1e-15 else float(res.x)


def build_predictors(
    preview: np.ndarray, retrain: np.ndarray, shares: np.ndarray
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Construct (n_seeds, 6, 8) prediction tensors for primary and diagnostic models."""
    n_seeds = retrain.shape[0]
    n1_zero = np.zeros_like(retrain)
    n2_class_mean = np.zeros_like(retrain)
    n3_size_ols = np.zeros_like(retrain)
    n3_size_l1 = np.zeros_like(retrain)
    n3_size_perclass = np.zeros_like(retrain)
    n4_preview_r1 = preview[:, 0, :, :].copy()
    n4_preview_r15 = preview[:, -1, :, :].copy()
    n4_preview_r15_scaled = np.zeros_like(retrain)

    loso_alpha_ols = []
    loso_alpha_l1 = []
    loso_alpha_perclass = []
    loso_beta_r15 = []
    loso_class_means = []

    shares_denom = float(np.sum(shares ** 2))
    shares_cls_denom = np.sum(shares ** 2, axis=0)  # (8,)

    for s in range(n_seeds):
        train_mask = np.arange(n_seeds) != s
        y_tr = retrain[train_mask]  # (19, 6, 8)
        y_tr_mean = np.mean(y_tr, axis=0)  # (6, 8)

        # N2: per-class mean cost over all centers on the 19 training seeds
        cls_mean = np.mean(y_tr, axis=(0, 1))  # (8,)
        n2_class_mean[s] = np.broadcast_to(cls_mean, (N_CLIENTS, N_CLASSES))
        loso_class_means.append(cls_mean.tolist())

        # N3 (primary): single scalar proportionality constant via LOSO OLS
        alpha_ols = float(np.sum(shares * y_tr_mean) / shares_denom)
        n3_size_ols[s] = alpha_ols * shares
        loso_alpha_ols.append(alpha_ols)

        # N3 diagnostic L1: single scalar proportionality constant via LOSO MAE
        x_tr = np.broadcast_to(shares, y_tr.shape)
        alpha_l1 = fit_l1_scale(x_tr, y_tr)
        n3_size_l1[s] = alpha_l1 * shares
        loso_alpha_l1.append(alpha_l1)

        # N3 diagnostic per-class: oracle per-class LOSO scales
        alpha_cls = np.sum(shares * y_tr_mean, axis=0) / shares_cls_denom
        n3_size_perclass[s] = shares * alpha_cls[None, :]
        loso_alpha_perclass.append(alpha_cls.tolist())

        # N4 diagnostic scaled: LOSO scalar calibration of round-15 preview
        p_tr = n4_preview_r15[train_mask]
        beta_ols = float(np.sum(p_tr * y_tr) / np.sum(p_tr ** 2))
        n4_preview_r15_scaled[s] = beta_ols * n4_preview_r15[s]
        loso_beta_r15.append(beta_ols)

    preds = {
        "N1_zero": n1_zero,
        "N2_class_mean": n2_class_mean,
        "N3_center_size": n3_size_ols,
        "N4_preview_r1": n4_preview_r1,
        "N4_preview_r15": n4_preview_r15,
        "N3_center_size_l1": n3_size_l1,
        "N3_center_size_perclass": n3_size_perclass,
        "N4_preview_r15_scaled": n4_preview_r15_scaled,
    }
    fit_info = {
        "N3_alpha_ols_mean": float(np.mean(loso_alpha_ols)),
        "N3_alpha_ols_std": float(np.std(loso_alpha_ols, ddof=0)),
        "N3_alpha_ols_per_seed": loso_alpha_ols,
        "N3_alpha_l1_mean": float(np.mean(loso_alpha_l1)),
        "N3_alpha_l1_std": float(np.std(loso_alpha_l1, ddof=0)),
        "N3_alpha_l1_per_seed": loso_alpha_l1,
        "N3_alpha_perclass_mean": np.mean(loso_alpha_perclass, axis=0).tolist(),
        "N4_r15_beta_ols_mean": float(np.mean(loso_beta_r15)),
        "N4_r15_beta_ols_std": float(np.std(loso_beta_r15, ddof=0)),
        "N2_class_mean_avg": np.mean(loso_class_means, axis=0).tolist(),
    }
    return preds, fit_info


def safe_corr(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Compute Pearson r and Spearman rho; return (nan, nan) if either vector is constant."""
    p_flat = p.ravel()
    y_flat = y.ravel()
    if p_flat.size < 2 or np.std(p_flat) < 1e-15 or np.std(y_flat) < 1e-15:
        return float("nan"), float("nan")
    r_val = float(pearsonr(p_flat, y_flat)[0])
    rho_val = float(spearmanr(p_flat, y_flat)[0])
    return r_val, rho_val


def summarize_array(vals: list[float] | np.ndarray) -> dict[str, float | int]:
    """Return mean, std (ddof=0 and ddof=1), min, max, and finite count."""
    arr = np.asarray(vals, dtype=float)
    finite = arr[np.isfinite(arr)]
    n_valid = int(finite.size)
    if n_valid == 0:
        return {
            "n_valid": 0,
            "mean": float("nan"),
            "std": float("nan"),
            "std_ddof1": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
        }
    return {
        "n_valid": n_valid,
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite, ddof=0)),
        "std_ddof1": float(np.std(finite, ddof=1)) if n_valid > 1 else 0.0,
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
    }


def evaluate_slice(
    pred_slice: np.ndarray, target_slice: np.ndarray
) -> tuple[dict[str, object], list[dict[str, float | int]]]:
    """Evaluate a predictor on a slice of shape (n_seeds, ...)."""
    n_seeds = target_slice.shape[0]
    pearsons: list[float] = []
    spearmans: list[float] = []
    maes: list[float] = []
    sign_all: list[float] = []
    sign_nonzero: list[float] = []
    sign_gt002: list[float] = []
    per_seed_rows: list[dict[str, float | int]] = []

    for s in range(n_seeds):
        p = pred_slice[s].ravel()
        y = target_slice[s].ravel()
        r_val, rho_val = safe_corr(p, y)
        mae_val = float(np.mean(np.abs(p - y)))
        sa_all = float(np.mean(np.sign(p) == np.sign(y)))

        nz = np.abs(y) > 1e-12
        sa_nz = float(np.mean(np.sign(p[nz]) == np.sign(y[nz]))) if np.any(nz) else float("nan")

        gt002 = np.abs(y) > 0.02
        sa_gt002 = (
            float(np.mean(np.sign(p[gt002]) == np.sign(y[gt002])))
            if np.any(gt002)
            else float("nan")
        )

        pearsons.append(r_val)
        spearmans.append(rho_val)
        maes.append(mae_val)
        sign_all.append(sa_all)
        sign_nonzero.append(sa_nz)
        sign_gt002.append(sa_gt002)

        per_seed_rows.append(
            {
                "seed": s,
                "pearson": r_val,
                "spearman": rho_val,
                "mae": mae_val,
                "sign_agree_all": sa_all,
                "sign_agree_nonzero": sa_nz,
                "sign_agree_gt002": sa_gt002,
            }
        )

    # 20-seed mean matrix metrics (for reference alongside single-seed stats)
    p_mean = np.mean(pred_slice, axis=0).ravel()
    y_mean = np.mean(target_slice, axis=0).ravel()
    m20_r, m20_rho = safe_corr(p_mean, y_mean)
    m20_mae = float(np.mean(np.abs(p_mean - y_mean)))
    m20_sa_all = float(np.mean(np.sign(p_mean) == np.sign(y_mean)))
    m20_nz = np.abs(y_mean) > 1e-12
    m20_sa_nz = (
        float(np.mean(np.sign(p_mean[m20_nz]) == np.sign(y_mean[m20_nz])))
        if np.any(m20_nz)
        else float("nan")
    )
    m20_gt002 = np.abs(y_mean) > 0.02
    m20_sa_gt002 = (
        float(np.mean(np.sign(p_mean[m20_gt002]) == np.sign(y_mean[m20_gt002])))
        if np.any(m20_gt002)
        else float("nan")
    )
    m20_gt002_hits = int(np.sum(np.sign(p_mean[m20_gt002]) == np.sign(y_mean[m20_gt002])))
    m20_gt002_total = int(np.sum(m20_gt002))

    summary = {
        "pearson": summarize_array(pearsons),
        "spearman": summarize_array(spearmans),
        "mae": summarize_array(maes),
        "sign_agree_all": summarize_array(sign_all),
        "sign_agree_nonzero": summarize_array(sign_nonzero),
        "sign_agree_gt002": summarize_array(sign_gt002),
        "mean20": {
            "pearson": m20_r,
            "spearman": m20_rho,
            "mae": m20_mae,
            "sign_agree_all": m20_sa_all,
            "sign_agree_nonzero": m20_sa_nz,
            "sign_agree_gt002": m20_sa_gt002,
            "sign_agree_gt002_hits": m20_gt002_hits,
            "sign_agree_gt002_total": m20_gt002_total,
        },
    }
    return summary, per_seed_rows


def paired_delta_stats(
    rows_a: list[dict[str, float | int]],
    rows_b: list[dict[str, float | int]],
    metric: str,
    rng: np.random.Generator,
    n_boot: int = 10000,
    higher_is_better: bool = True,
) -> dict[str, float | int]:
    """Compute paired difference (A - B) across seeds where both A and B are finite."""
    va = np.array([float(r[metric]) for r in rows_a], dtype=float)
    vb = np.array([float(r[metric]) for r in rows_b], dtype=float)
    valid = np.isfinite(va) & np.isfinite(vb)
    da = va[valid]
    db = vb[valid]
    diff = da - db
    n = int(diff.size)
    if n == 0:
        return {
            "n_paired": 0,
            "diff_mean": float("nan"),
            "diff_std": float("nan"),
            "diff_std_ddof1": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "wins_a": 0,
            "ties": 0,
            "wins_b": 0,
            "ttest_p": float("nan"),
            "wilcoxon_p": float("nan"),
        }

    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(diff[idx], axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    if higher_is_better:
        wins_a = int(np.sum(diff > 1e-15))
        wins_b = int(np.sum(diff < -1e-15))
    else:
        wins_a = int(np.sum(diff < -1e-15))
        wins_b = int(np.sum(diff > 1e-15))
    ties = n - wins_a - wins_b

    t_p = float(ttest_rel(da, db).pvalue) if n > 1 and np.std(diff) > 1e-15 else float("nan")
    nz_diff = diff[np.abs(diff) > 1e-15]
    if nz_diff.size >= 2:
        w_p = float(wilcoxon(nz_diff).pvalue)
    else:
        w_p = float("nan")

    return {
        "n_paired": n,
        "diff_mean": float(np.mean(diff)),
        "diff_std": float(np.std(diff, ddof=0)),
        "diff_std_ddof1": float(np.std(diff, ddof=1)) if n > 1 else 0.0,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "wins_a": wins_a,
        "ties": ties,
        "wins_b": wins_b,
        "ttest_p": t_p,
        "wilcoxon_p": w_p,
    }


def verify_sign_conventions(
    preview: np.ndarray, retrain: np.ndarray, coalition_path: Path
) -> dict[str, object]:
    """Verify positive-cost sign convention against coalition_recall_seeds.npy and preview.py."""
    checks: dict[str, object] = {
        "convention": "cost[k, c] = full_recall[c] - recall_without_k[c] (positive = recall drop when center k excluded)",
    }
    if coalition_path.exists():
        v_seeds = np.load(coalition_path)  # (64, 20, 8)
        loo_exact = np.stack([v_seeds[63] - v_seeds[63 ^ (1 << k)] for k in range(N_CLIENTS)], axis=1)
        checks["max_abs_diff_retrain_vs_coalition_loo"] = float(np.max(np.abs(retrain - loo_exact)))
        checks["max_abs_diff_retrain_vs_neg_coalition_loo"] = float(np.max(np.abs(retrain + loo_exact)))

    run_s0 = ROOT / "runs" / "fedavg_atkNone_s0" / "updates" / "r14_c0.npy"
    if run_s0.exists():
        from preview import preview_exclusion

        res14 = preview_exclusion("fedavg_atkNone_s0", 14, 0, rule="fedavg")
        res0 = preview_exclusion("fedavg_atkNone_s0", 0, 0, rule="fedavg")
        checks["max_abs_diff_preview_s0_r15_vs_class_costs"] = float(
            np.max(np.abs(np.asarray(res14["class_costs"]) - preview[0, 14, 0]))
        )
        checks["max_abs_diff_preview_s0_r1_vs_class_costs"] = float(
            np.max(np.abs(np.asarray(res0["class_costs"]) - preview[0, 0, 0]))
        )
    return checks


def flatten_summary_row(scope: str, predictor: str, summary: dict[str, object]) -> dict[str, object]:
    """Flatten nested summary dict into a flat CSV record."""
    p = summary["pearson"]
    s = summary["spearman"]
    m = summary["mae"]
    sa_all = summary["sign_agree_all"]
    sa_nz = summary["sign_agree_nonzero"]
    sa_gt = summary["sign_agree_gt002"]
    m20 = summary["mean20"]
    return {
        "scope": scope,
        "predictor": predictor,
        "n_valid_corr": p["n_valid"],
        "pearson_mean": p["mean"],
        "pearson_std": p["std"],
        "pearson_std_ddof1": p["std_ddof1"],
        "pearson_min": p["min"],
        "pearson_max": p["max"],
        "spearman_mean": s["mean"],
        "spearman_std": s["std"],
        "spearman_std_ddof1": s["std_ddof1"],
        "spearman_min": s["min"],
        "spearman_max": s["max"],
        "mae_mean": m["mean"],
        "mae_std": m["std"],
        "mae_std_ddof1": m["std_ddof1"],
        "sign_agree_all_mean": sa_all["mean"],
        "sign_agree_all_std": sa_all["std"],
        "sign_agree_nonzero_mean": sa_nz["mean"],
        "sign_agree_nonzero_std": sa_nz["std"],
        "sign_agree_gt002_mean": sa_gt["mean"],
        "sign_agree_gt002_std": sa_gt["std"],
        "mean20_pearson": m20["pearson"],
        "mean20_spearman": m20["spearman"],
        "mean20_mae": m20["mae"],
        "mean20_sign_agree_all": m20["sign_agree_all"],
        "mean20_sign_agree_nonzero": m20["sign_agree_nonzero"],
        "mean20_sign_agree_gt002": m20["sign_agree_gt002"],
        "mean20_sign_agree_gt002_hits": m20["sign_agree_gt002_hits"],
        "mean20_sign_agree_gt002_total": m20["sign_agree_gt002_total"],
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def fmt_ms(d: dict[str, object], digits: int = 4) -> str:
    if d["n_valid"] == 0 or not np.isfinite(d["mean"]):
        return "NaN (const)"
    return f"{d['mean']:.{digits}f} +- {d['std']:.{digits}f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RQ3 preview against naive predictors.")
    parser.add_argument(
        "--npz",
        type=Path,
        default=ROOT / "results" / "rq3_preview_vs_retrain.npz",
        help="Path to rq3_preview_vs_retrain.npz",
    )
    parser.add_argument(
        "--features",
        type=Path,
        default=ROOT / "features",
        help="Directory containing center_k_train.npz files",
    )
    parser.add_argument(
        "--coalition",
        type=Path,
        default=ROOT / "reference" / "coalition_recall_seeds.npy",
        help="Path to coalition_recall_seeds.npy for sign verification",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=ROOT / "results" / "rq3_naive",
        help="Directory to write CSV and JSON results",
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for paired bootstrap CIs")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    args.outdir.mkdir(parents=True, exist_ok=True)

    with np.load(args.npz) as data:
        preview = np.asarray(data["preview"], dtype=np.float64)  # (seeds, rounds, 6, 8)
        retrain = np.asarray(data["retrain"], dtype=np.float64)  # (20, 6, 8)

    if preview.ndim != 4 or preview.shape[0] != 20 or preview.shape[2:] != (N_CLIENTS, N_CLASSES):
        raise ValueError(f"Unexpected preview shape: {preview.shape}")
    if retrain.shape != (20, N_CLIENTS, N_CLASSES):
        raise ValueError(f"Unexpected retrain shape: {retrain.shape}")

    sign_checks = verify_sign_conventions(preview, retrain, args.coalition)
    counts = load_class_counts(args.features)  # (6, 8)
    class_totals = counts.sum(axis=0, keepdims=True)
    shares = counts.astype(np.float64) / class_totals.astype(np.float64)  # (6, 8)

    preds, fit_info = build_predictors(preview, retrain, shares)

    primary_order = [
        "N1_zero",
        "N2_class_mean",
        "N3_center_size",
        "N4_preview_r1",
        "N4_preview_r15",
    ]
    all_order = primary_order + [
        "N3_center_size_l1",
        "N3_center_size_perclass",
        "N4_preview_r15_scaled",
    ]

    scopes: dict[str, tuple[slice | int, str]] = {
        "all_48": (slice(None), "All 48 (center, class) pairs"),
        "DF_5": (5, "DF (class 5, 6 centers)"),
        "VASC_6": (6, "VASC (class 6, 6 centers)"),
    }

    summary_rows: list[dict[str, object]] = []
    per_seed_csv_rows: list[dict[str, object]] = []
    nested_results: dict[str, dict[str, object]] = {}
    per_seed_store: dict[tuple[str, str], list[dict[str, float | int]]] = {}

    for scope_key, (cls_sel, _) in scopes.items():
        nested_results[scope_key] = {}
        y_slice = retrain[:, :, cls_sel]
        for pred_name in all_order:
            p_slice = preds[pred_name][:, :, cls_sel]
            summary, seed_rows = evaluate_slice(p_slice, y_slice)
            nested_results[scope_key][pred_name] = summary
            per_seed_store[(scope_key, pred_name)] = seed_rows
            summary_rows.append(flatten_summary_row(scope_key, pred_name, summary))
            for sr in seed_rows:
                per_seed_csv_rows.append({"scope": scope_key, "predictor": pred_name, **sr})

    # Per-class full breakdown across all 8 classes for completeness
    per_class_rows: list[dict[str, object]] = []
    for c in range(N_CLASSES):
        cname = f"{CLASS_NAMES[c]}_{c}"
        y_slice = retrain[:, :, c]
        for pred_name in all_order:
            p_slice = preds[pred_name][:, :, c]
            summary, _ = evaluate_slice(p_slice, y_slice)
            per_class_rows.append(flatten_summary_row(cname, pred_name, summary))

    # Round-by-round trajectory of preview (rounds 1..15)
    round_rows: list[dict[str, object]] = []
    for t in range(preview.shape[1]):
        for scope_key, (cls_sel, _) in scopes.items():
            p_slice = preview[:, t, :, cls_sel]
            y_slice = retrain[:, :, cls_sel]
            summary, _ = evaluate_slice(p_slice, y_slice)
            row = flatten_summary_row(scope_key, f"preview_r{t + 1}", summary)
            row = {"round": t + 1, **row}
            round_rows.append(row)

    # Paired head-to-head comparisons (per-seed paired differences)
    comparisons = [
        ("N4_preview_r15", "N3_center_size"),
        ("N4_preview_r15", "N4_preview_r1"),
        ("N4_preview_r15", "N2_class_mean"),
        ("N4_preview_r15", "N1_zero"),
        ("N4_preview_r1", "N3_center_size"),
        ("N4_preview_r15", "N3_center_size_l1"),
        ("N4_preview_r15", "N3_center_size_perclass"),
    ]
    paired_results: dict[str, dict[str, object]] = {}
    for scope_key in scopes:
        paired_results[scope_key] = {}
        for m_a, m_b in comparisons:
            pair_key = f"{m_a}_vs_{m_b}"
            rows_a = per_seed_store[(scope_key, m_a)]
            rows_b = per_seed_store[(scope_key, m_b)]
            paired_results[scope_key][pair_key] = {
                "pearson": paired_delta_stats(rows_a, rows_b, "pearson", rng, higher_is_better=True),
                "spearman": paired_delta_stats(rows_a, rows_b, "spearman", rng, higher_is_better=True),
                "mae": paired_delta_stats(rows_a, rows_b, "mae", rng, higher_is_better=False),
                "sign_agree_all": paired_delta_stats(
                    rows_a, rows_b, "sign_agree_all", rng, higher_is_better=True
                ),
                "sign_agree_nonzero": paired_delta_stats(
                    rows_a, rows_b, "sign_agree_nonzero", rng, higher_is_better=True
                ),
                "sign_agree_gt002": paired_delta_stats(
                    rows_a, rows_b, "sign_agree_gt002", rng, higher_is_better=True
                ),
            }

    # Save outputs
    write_csv(args.outdir / "summary_metrics.csv", summary_rows)
    write_csv(args.outdir / "per_seed_metrics.csv", per_seed_csv_rows)
    write_csv(args.outdir / "per_class_metrics.csv", per_class_rows)
    write_csv(args.outdir / "round_trajectory.csv", round_rows)

    json_payload = {
        "seed": args.seed,
        "sign_verification": sign_checks,
        "class_names": CLASS_NAMES,
        "train_counts": counts.tolist(),
        "train_class_shares": shares.tolist(),
        "loso_fit_info": fit_info,
        "mean20_matrices": {
            "retrain": np.mean(retrain, axis=0).tolist(),
            "retrain_std": np.std(retrain, axis=0, ddof=0).tolist(),
            "N3_center_size": np.mean(preds["N3_center_size"], axis=0).tolist(),
            "N4_preview_r1": np.mean(preds["N4_preview_r1"], axis=0).tolist(),
            "N4_preview_r15": np.mean(preds["N4_preview_r15"], axis=0).tolist(),
        },
        "summary": nested_results,
        "paired_comparisons": paired_results,
    }
    (args.outdir / "rq3_naive.json").write_text(
        json.dumps(json_payload, indent=2, allow_nan=True), encoding="utf-8"
    )

    # Print concise console table
    for scope_key, (_, scope_label) in scopes.items():
        print(f"\n=== {scope_label} [{scope_key}] ===")
        header = (
            f"{'Predictor':24s} | {'Pearson r':17s} | {'Spearman rho':17s} | "
            f"{'MAE':17s} | {'Sign(all)':15s} | {'Sign(y!=0)':15s} | {'20s r':7s}"
        )
        print(header)
        print("-" * len(header))
        for pred_name in all_order:
            s = nested_results[scope_key][pred_name]
            m20_r = s["mean20"]["pearson"]
            m20_str = f"{m20_r:.4f}" if np.isfinite(m20_r) else "  NaN  "
            print(
                f"{pred_name:24s} | {fmt_ms(s['pearson']):17s} | {fmt_ms(s['spearman']):17s} | "
                f"{fmt_ms(s['mae']):17s} | {fmt_ms(s['sign_agree_all']):15s} | "
                f"{fmt_ms(s['sign_agree_nonzero']):15s} | {m20_str:7s}"
            )


if __name__ == "__main__":
    main()
