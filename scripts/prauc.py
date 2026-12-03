"""Supplementary PR-AUC (one-vs-rest step-wise Average Precision) at 50 rounds for RQ1 models.

Runs 30 configurations (agg in {fedavg, trimmed, krum} x attack in {None, 0} x seeds 0..4)
under run_id `prauc_{agg}_atk{attack}_s{seed}`, verifies exact determinism against
`results/r50/attacks_c0_c3/sweep_raw.npz`, reconstructs round-49 global weights via
`engine.AGG[agg]` exactly as `scripts/bootstrap_ci.py`, computes pooled-test softmax
probabilities and pure-numpy step-wise Average Precision per class, cleans up intermediate
update files `r{0..48}_*`, and writes `results/prauc/prauc_per_seed.csv` and
`results/prauc/prauc_summary.csv`.

Usage:
    .venv/bin/python scripts/prauc.py
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import contract
import engine
from contract import CLASS_NAMES, N_CLASSES
from scripts.bootstrap_ci import load_pooled_test, reconstruct_global_weights

RULES = ["fedavg", "trimmed", "krum"]
ATTACKS = [None, 0]


def softmax_scores(W, X):
    """Computes row-wise softmax probabilities on features X using linear head W."""
    logits = (X @ W[:-1] + W[-1]).astype(np.float64)
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    return probs


def average_precision_binary(y_true_bin, y_score):
    """Pure-numpy step-wise Average Precision matching sklearn.metrics.average_precision_score.

    Groups tied scores at distinct threshold boundaries before computing cumulative TP/FP,
    so ties are order-independent and constant scores yield exact class prevalence.
    """
    y_true_bin = np.asarray(y_true_bin, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y_true_bin == 1))
    if n_pos == 0:
        return float("nan")
    order = np.argsort(y_score, kind="mergesort")[::-1]
    score_sorted = y_score[order]
    true_sorted = (y_true_bin[order] == 1).astype(np.float64)
    distinct_idx = np.where(np.diff(score_sorted))[0]
    thresh_idx = np.r_[distinct_idx, true_sorted.size - 1]
    tps = np.cumsum(true_sorted)[thresh_idx]
    fps = (1 + thresh_idx).astype(np.float64) - tps
    precision = tps / (tps + fps)
    recall = tps / n_pos
    delta_recall = np.diff(np.r_[0.0, recall])
    return float(np.sum(delta_recall * precision))


def cleanup_intermediate_updates(run_id, final_round):
    """Deletes runs/{run_id}/updates/r{0..final_round-1}_* while keeping r{final_round}_*."""
    upd_dir = contract.RUNS_DIR / run_id / "updates"
    removed = 0
    if not upd_dir.exists():
        return removed
    for t in range(final_round):
        for p in upd_dir.glob(f"r{t}_*"):
            p.unlink()
            removed += 1
    return removed


def main():
    parser = argparse.ArgumentParser(
        description="Compute 50-round pooled-test one-vs-rest PR-AUC (step-wise AP) for RQ1 models."
    )
    parser.add_argument("--rounds", type=int, default=50, help="Federation rounds (default: 50).")
    parser.add_argument("--seeds", type=int, default=5, help="Number of seeds 0..seeds-1 (default: 5).")
    parser.add_argument("--features", default="features", help="Features directory (default: features).")
    parser.add_argument("--runs-dir", default="runs", help="Runs directory (default: runs).")
    parser.add_argument(
        "--sweep-npz",
        default="results/r50/attacks_c0_c3/sweep_raw.npz",
        help="50-round reference sweep_raw.npz for determinism verification.",
    )
    parser.add_argument("--out", default="results/prauc", help="Output directory (default: results/prauc).")
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Skip engine.run if runs/prauc_* round_49.json and r49 updates already exist.",
    )
    args = parser.parse_args()

    contract.FEATURES_DIR = Path(args.features)
    contract.RUNS_DIR = Path(args.runs_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    final_round = args.rounds - 1
    configs = [
        (agg, atk, seed, f"prauc_{agg}_atk{atk}_s{seed}")
        for atk in ATTACKS
        for agg in RULES
        for seed in range(args.seeds)
    ]
    for _, _, _, run_id in configs:
        if run_id.startswith("sweep_"):
            raise ValueError(f"Forbidden run_id prefix 'sweep_': {run_id}")

    # 1. Execute 30 runs
    if not args.skip_train:
        for agg, atk, seed, run_id in configs:
            engine.run(agg=agg, rounds=args.rounds, attack=atk, seed=seed, run_id=run_id)

    # 2. Mandatory determinism check against results/r50/attacks_c0_c3/sweep_raw.npz BEFORE PR-AUC
    sweep_ref = np.load(args.sweep_npz)
    det_records = []
    max_det_diff = 0.0
    mismatches = []

    for agg, atk, seed, run_id in configs:
        round_path = contract.RUNS_DIR / run_id / f"round_{final_round}.json"
        rec = json.loads(round_path.read_text(encoding="utf-8"))
        logged = np.array(rec["global_class_recall"], dtype=np.float64)
        ref_key = f"{agg}_atk{atk}_dpinf"
        ref_row = np.array(sweep_ref[ref_key][seed], dtype=np.float64)
        diff = np.abs(logged - ref_row)
        run_max_diff = float(np.nanmax(diff))
        max_det_diff = max(max_det_diff, run_max_diff)
        det_records.append({
            "run_id": run_id,
            "ref_key": ref_key,
            "seed": seed,
            "max_abs_diff": run_max_diff,
        })
        if run_max_diff > 1e-12 or np.isnan(run_max_diff):
            mismatches.append({
                "run_id": run_id,
                "ref_key": ref_key,
                "seed": seed,
                "max_abs_diff": run_max_diff,
                "logged": logged.tolist(),
                "ref_row": ref_row.tolist(),
            })

    print(f"\nDeterminism check across {len(configs)} runs vs {args.sweep_npz}: max |diff| = {max_det_diff:.3e}")
    if mismatches:
        err_path = out_dir / "determinism_mismatch.json"
        err_path.write_text(json.dumps({"max_abs_diff": max_det_diff, "mismatches": mismatches}, indent=2))
        print(f"ERROR: Determinism check FAILED ({len(mismatches)} mismatches > 1e-12). Wrote {err_path}. Stopping.")
        sys.exit(1)

    # 3. Reconstruct final global W from r49 updates, verify argmax recall, compute softmax & PR-AUC
    Xg, yg = load_pooled_test()
    n_total = int(len(yg))
    class_counts = np.bincount(yg, minlength=N_CLASSES)
    prevalences = class_counts.astype(np.float64) / n_total

    max_recon_diff = 0.0
    per_seed_rows = []
    # Store arrays (seeds, N_CLASSES) per (agg, atk)
    rec_by_cond = {(agg, atk): np.empty((args.seeds, N_CLASSES), dtype=np.float64) for atk in ATTACKS for agg in RULES}
    ap_by_cond = {(agg, atk): np.empty((args.seeds, N_CLASSES), dtype=np.float64) for atk in ATTACKS for agg in RULES}
    # Diagnostics on rare classes (pred-as-NV rate, mean prob of true class vs NV on positives)
    nv_idx = CLASS_NAMES.index("NV")
    pred_as_nv_by_cond = {
        (agg, atk): np.empty((args.seeds, N_CLASSES), dtype=np.float64) for atk in ATTACKS for agg in RULES
    }
    mean_p_self_by_cond = {
        (agg, atk): np.empty((args.seeds, N_CLASSES), dtype=np.float64) for atk in ATTACKS for agg in RULES
    }
    mean_p_nv_by_cond = {
        (agg, atk): np.empty((args.seeds, N_CLASSES), dtype=np.float64) for atk in ATTACKS for agg in RULES
    }

    total_removed_files = 0

    for agg, atk, seed, run_id in configs:
        W, t, rec, meta, agg_name, active, _ = reconstruct_global_weights(run_id, round_t=final_round)
        assert t == final_round and agg_name == agg

        logged_rec = np.array(rec["global_class_recall"], dtype=np.float64)
        recon_rec = np.array(engine.class_recall(W, Xg, yg), dtype=np.float64)
        recon_diff = float(np.nanmax(np.abs(recon_rec - logged_rec)))
        max_recon_diff = max(max_recon_diff, recon_diff)
        if recon_diff > 1e-12 or np.isnan(recon_diff):
            raise RuntimeError(
                f"Reconstructed W recall mismatch for {run_id}: max |diff| = {recon_diff:.3e} (> 1e-12)"
            )

        probs = softmax_scores(W, Xg)
        y_pred = probs.argmax(axis=1)
        # Confirm probs.argmax matches engine.predict recall as well
        prob_rec = np.array(
            [float((y_pred[yg == c] == c).mean()) for c in range(N_CLASSES)], dtype=np.float64
        )
        if float(np.max(np.abs(prob_rec - logged_rec))) > 1e-12:
            raise RuntimeError(f"Softmax argmax recall mismatch for {run_id}")

        aps = np.array(
            [average_precision_binary((yg == c).astype(np.int64), probs[:, c]) for c in range(N_CLASSES)],
            dtype=np.float64,
        )

        rec_by_cond[agg, atk][seed] = recon_rec
        ap_by_cond[agg, atk][seed] = aps

        for c in range(N_CLASSES):
            mask_c = (yg == c)
            pred_as_nv_by_cond[agg, atk][seed, c] = float((y_pred[mask_c] == nv_idx).mean())
            mean_p_self_by_cond[agg, atk][seed, c] = float(probs[mask_c, c].mean())
            mean_p_nv_by_cond[agg, atk][seed, c] = float(probs[mask_c, nv_idx].mean())

        atk_str = "none" if atk is None else str(atk)
        for c, cname in enumerate(CLASS_NAMES):
            per_seed_rows.append([
                run_id,
                agg,
                atk_str,
                seed,
                c,
                cname,
                int(class_counts[c]),
                float(prevalences[c]),
                float(recon_rec[c]),
                float(aps[c]),
                float(aps[c] / prevalences[c]),
            ])

        # 4. Delete runs/prauc_*/updates/r{0..48}_* files to save disk (keep r49)
        if not args.skip_train:
            total_removed_files += cleanup_intermediate_updates(run_id, final_round)

    print(f"Reconstruction check (W from r49 updates vs round_49.json): max |diff| = {max_recon_diff:.3e}")
    if not args.skip_train:
        print(f"Cleaned up {total_removed_files} intermediate update files (r0..r{final_round - 1}); kept r{final_round}.")

    # 5. Save results/prauc/prauc_per_seed.csv and prauc_summary.csv
    per_seed_csv = out_dir / "prauc_per_seed.csv"
    with open(per_seed_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "run_id",
            "rule",
            "attack",
            "seed",
            "class_idx",
            "class",
            "n_pos",
            "prevalence",
            "recall",
            "prauc",
            "prauc_over_prevalence",
        ])
        w.writerows(per_seed_rows)

    summary_rows = []
    diag_summary = {}
    for atk in ATTACKS:
        atk_str = "none" if atk is None else str(atk)
        for agg in RULES:
            R = rec_by_cond[agg, atk]
            A = ap_by_cond[agg, atk]
            P_nv_rate = pred_as_nv_by_cond[agg, atk]
            P_self = mean_p_self_by_cond[agg, atk]
            P_nv = mean_p_nv_by_cond[agg, atk]

            cond_key = f"{agg}_atk{atk_str}"
            diag_summary[cond_key] = {
                "bal_acc_mean": float(R.mean(axis=1).mean()),
                "bal_acc_std": float(R.mean(axis=1).std()),
                "macro_prauc_mean": float(A.mean(axis=1).mean()),
                "macro_prauc_std": float(A.mean(axis=1).std()),
                "per_class": {},
            }

            for c, cname in enumerate(CLASS_NAMES):
                rec_m, rec_s = float(R[:, c].mean()), float(R[:, c].std())
                ap_m, ap_s = float(A[:, c].mean()), float(A[:, c].std())
                prev = float(prevalences[c])
                summary_rows.append([
                    agg,
                    atk_str,
                    c,
                    cname,
                    int(class_counts[c]),
                    prev,
                    rec_m,
                    rec_s,
                    ap_m,
                    ap_s,
                    float(ap_m / prev),
                ])
                diag_summary[cond_key]["per_class"][cname] = {
                    "n_pos": int(class_counts[c]),
                    "prevalence": prev,
                    "recall_mean": rec_m,
                    "recall_std": rec_s,
                    "recall_seeds": R[:, c].tolist(),
                    "prauc_mean": ap_m,
                    "prauc_std": ap_s,
                    "prauc_seeds": A[:, c].tolist(),
                    "prauc_over_prevalence": float(ap_m / prev),
                    "pred_as_nv_mean": float(P_nv_rate[:, c].mean()),
                    "pred_as_nv_std": float(P_nv_rate[:, c].std()),
                    "mean_prob_true_class": float(P_self[:, c].mean()),
                    "mean_prob_nv_on_true_class": float(P_nv[:, c].mean()),
                }

    summary_csv = out_dir / "prauc_summary.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "rule",
            "attack",
            "class_idx",
            "class",
            "n_pos",
            "prevalence",
            "recall_mean",
            "recall_std",
            "prauc_mean",
            "prauc_std",
            "prauc_over_prevalence",
        ])
        w.writerows(summary_rows)

    diag_json = out_dir / "prauc_diagnostics.json"
    diag_json.write_text(
        json.dumps(
            {
                "rounds": args.rounds,
                "final_round": final_round,
                "seeds": list(range(args.seeds)),
                "n_runs": len(configs),
                "n_pooled_test": n_total,
                "class_counts": {CLASS_NAMES[c]: int(class_counts[c]) for c in range(N_CLASSES)},
                "prevalences": {CLASS_NAMES[c]: float(prevalences[c]) for c in range(N_CLASSES)},
                "determinism_check": {
                    "reference_npz": args.sweep_npz,
                    "max_abs_diff": max_det_diff,
                    "passed": bool(max_det_diff <= 1e-12),
                },
                "reconstruction_check": {
                    "max_abs_diff": max_recon_diff,
                    "passed": bool(max_recon_diff <= 1e-12),
                },
                "conditions": diag_summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Print readable console summary
    for atk in ATTACKS:
        atk_str = "none" if atk is None else str(atk)
        print(f"\n=== Attack: {atk_str} (50 rounds, {args.seeds} seeds) ===")
        header = f"{'Class':5s} {'N':>4s} {'Prev':>6s} | " + " | ".join(
            f"{agg:^25s}" for agg in RULES
        )
        print(header)
        print("-" * len(header))
        for c, cname in enumerate(CLASS_NAMES):
            cells = []
            for agg in RULES:
                d = diag_summary[f"{agg}_atk{atk_str}"]["per_class"][cname]
                cells.append(
                    f"R={d['recall_mean']:.3f}±{d['recall_std']:.3f} AP={d['prauc_mean']:.3f}±{d['prauc_std']:.3f}"
                )
            print(f"{cname:5s} {class_counts[c]:4d} {prevalences[c]:6.4f} | " + " | ".join(cells))

    print(f"\nWrote {per_seed_csv}, {summary_csv}, and {diag_json}")


if __name__ == "__main__":
    main()
