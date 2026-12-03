"""Baselines and round-budget evaluation on Fed-ISIC2019 features (Task P0.1).

Compares three training regimes across round budgets R in {15, 50, 100} and seeds 0..4:
  1. fedavg      : Size-weighted FedAvg via engine.run(agg="fedavg", attack=None).
  2. unweighted  : Equal-weight FedAvg (1/6 per center) registered at runtime in engine.AGG
                   as "fedavg_unweighted" without modifying engine.py.
  3. centralized : Pooled train data from all 6 centers trained with engine.local_train SGD
                   (same lr=0.05, bs=128, l2=1e-4) for an equivalent epoch budget (2 * R epochs),
                   evaluated on the pooled test set of all 6 centers.

Reads per-round convergence trajectories from runs/baseline_*/round_<t>.json and writes
summary/per-seed CSVs and JSON to results/baselines/.

Usage:
    .venv/bin/python scripts/baselines.py [--rounds 15 50 100] [--seeds 5] [--out results/baselines]
"""
import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import contract
import engine
from contract import CLASS_NAMES, FEAT_DIM, N_CLASSES, N_CLIENTS, load_features

METHODS = ["centralized", "fedavg", "unweighted"]
LOCAL_EPOCHS = 2
LR = 0.05
BS = 128
L2 = 1e-4


def agg_fedavg_unweighted(updates, sizes):
    """Equal-weight FedAvg: averages client weight matrices with uniform weight 1/K."""
    n = len(updates)
    w = np.full(n, 1.0 / n, dtype=float)
    return sum(wi * u for wi, u in zip(w, updates)), {k: (False, None) for k in range(n)}


def register_custom_aggregators():
    """Registers custom baseline aggregators in engine.AGG at runtime without editing engine.py."""
    engine.AGG["fedavg_unweighted"] = agg_fedavg_unweighted


def run_federated_baseline(method, rounds, seed, keep_updates=False):
    """Runs weighted ('fedavg') or equal-weight ('unweighted') FedAvg via engine.run and reads round logs."""
    agg_name = "fedavg" if method == "fedavg" else "fedavg_unweighted"
    run_id = f"baseline_{method}_r{rounds}_s{seed}"
    t0 = time.perf_counter()
    engine.run(agg=agg_name, rounds=rounds, attack=None, seed=seed, run_id=run_id)
    elapsed = time.perf_counter() - t0

    run_dir = contract.RUNS_DIR / run_id
    logs = [json.loads((run_dir / f"round_{t}.json").read_text()) for t in range(rounds)]
    if not keep_updates:
        shutil.rmtree(run_dir / "updates", ignore_errors=True)

    round_recalls = np.array([rec["global_class_recall"] for rec in logs], dtype=float)  # (rounds, 8)
    round_bal_acc = np.nanmean(round_recalls, axis=1)                                    # (rounds,)
    final_recall = round_recalls[-1]                                                     # (8,)
    final_bal_acc = float(round_bal_acc[-1])
    return {
        "run_id": run_id,
        "elapsed_sec": elapsed,
        "final_bal_acc": final_bal_acc,
        "final_class_recall": final_recall,
        "round_bal_acc": round_bal_acc,
        "round_class_recall": round_recalls,
    }


def run_centralized_baseline(X_train, y_train, X_test, y_test, rounds, seed):
    """Trains the linear softmax head on pooled data for R * 2 epochs with engine.local_train SGD.

    Stepping 2 epochs per round t in 0..R-1 with the same rng instance executes the exact same
    sequence of rng.permutation(len(X_train)) calls and mini-batch updates as a single call with
    epochs = 2 * R, while allowing round-equivalent convergence tracking.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    W = np.zeros((FEAT_DIM + 1, N_CLASSES))
    round_recalls = np.zeros((rounds, N_CLASSES), dtype=float)
    for t in range(rounds):
        W = engine.local_train(W, X_train, y_train, epochs=LOCAL_EPOCHS, lr=LR, bs=BS, l2=L2, rng=rng)
        round_recalls[t] = engine.class_recall(W, X_test, y_test)
    elapsed = time.perf_counter() - t0

    round_bal_acc = np.nanmean(round_recalls, axis=1)
    final_recall = round_recalls[-1]
    final_bal_acc = float(round_bal_acc[-1])
    print(
        f"baseline_centralized_r{rounds}_s{seed}: balanced acc={final_bal_acc:.3f} | "
        f"class recall={np.round(final_recall, 2).tolist()}"
    )
    return {
        "run_id": f"baseline_centralized_r{rounds}_s{seed}",
        "elapsed_sec": elapsed,
        "final_bal_acc": final_bal_acc,
        "final_class_recall": final_recall,
        "round_bal_acc": round_bal_acc,
        "round_class_recall": round_recalls,
    }


def summarize_array(arr):
    """Computes mean, population std (ddof=0, matching sweep.py), sample std (ddof=1), min, max."""
    arr = np.asarray(arr, dtype=float)
    return {
        "mean": float(np.nanmean(arr)),
        "std": float(np.nanstd(arr, ddof=0)),
        "std_ddof1": float(np.nanstd(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.nanmin(arr)),
        "max": float(np.nanmax(arr)),
    }


def fmt(mean, std, signed=False):
    return f"{mean:+.4f}±{std:.4f}" if signed else f"{mean:.4f}±{std:.4f}"


def main():
    parser = argparse.ArgumentParser(description="Run centralized, weighted FedAvg, and unweighted FedAvg baselines.")
    parser.add_argument("--rounds", type=int, nargs="+", default=[15, 50, 100],
                        help="round budgets R to evaluate (default: 15 50 100)")
    parser.add_argument("--seeds", type=int, default=5,
                        help="number of seeds 0..seeds-1 (default: 5)")
    parser.add_argument("--features", default="features",
                        help="feature directory (default: features)")
    parser.add_argument("--out", default="results/baselines",
                        help="output directory for CSV and JSON results")
    parser.add_argument("--keep-updates", action="store_true",
                        help="retain per-round .npy client weight files in runs/baseline_*/updates/")
    args = parser.parse_args()

    contract.FEATURES_DIR = Path(args.features)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    register_custom_aggregators()

    # Load pooled datasets once for centralized training & dataset metadata
    train_splits = [load_features(k, "train") for k in range(N_CLIENTS)]
    test_splits = [load_features(k, "test") for k in range(N_CLIENTS)]
    X_train = np.concatenate([d[0] for d in train_splits], axis=0)
    y_train = np.concatenate([d[1] for d in train_splits], axis=0)
    X_test = np.concatenate([t[0] for t in test_splits], axis=0)
    y_test = np.concatenate([t[1] for t in test_splits], axis=0)
    client_train_sizes = [int(len(d[1])) for d in train_splits]
    client_test_sizes = [int(len(t[1])) for t in test_splits]

    # Verify equivalence between R x 2-epoch calls and a single (2*R)-epoch call on a tiny check
    rng_a = np.random.default_rng(0)
    W_a = np.zeros((FEAT_DIM + 1, N_CLASSES))
    for _ in range(3):
        W_a = engine.local_train(W_a, X_train[:256], y_train[:256], epochs=LOCAL_EPOCHS, lr=LR, bs=BS, l2=L2, rng=rng_a)
    W_b = engine.local_train(
        np.zeros((FEAT_DIM + 1, N_CLASSES)),
        X_train[:256], y_train[:256],
        epochs=3 * LOCAL_EPOCHS, lr=LR, bs=BS, l2=L2, rng=np.random.default_rng(0),
    )
    assert np.allclose(W_a, W_b, atol=0.0, rtol=0.0), "Stepped local_train must match single-call epoch budget"

    seeds = list(range(args.seeds))
    rounds_list = list(args.rounds)

    t_start = time.perf_counter()
    results = {}  # results[R][method][seed] -> dict
    for R in rounds_list:
        results[R] = {m: {} for m in METHODS}
        print(f"\n=== Round budget R={R} (equivalent centralized epochs={R * LOCAL_EPOCHS}) ===")
        for s in seeds:
            results[R]["fedavg"][s] = run_federated_baseline("fedavg", R, s, keep_updates=args.keep_updates)
            results[R]["unweighted"][s] = run_federated_baseline("unweighted", R, s, keep_updates=args.keep_updates)
            results[R]["centralized"][s] = run_centralized_baseline(X_train, y_train, X_test, y_test, R, s)
    total_elapsed = time.perf_counter() - t_start

    # Build structured summaries, paired gaps, and CSV rows
    summary_rows = []
    per_seed_rows = []
    curve_rows = []
    json_payload = {
        "meta": {
            "features_dir": str(contract.FEATURES_DIR),
            "rounds_list": rounds_list,
            "seeds": seeds,
            "local_epochs_per_round": LOCAL_EPOCHS,
            "lr": LR,
            "batch_size": BS,
            "l2": L2,
            "n_train_total": int(len(y_train)),
            "n_test_total": int(len(y_test)),
            "client_train_sizes": client_train_sizes,
            "client_test_sizes": client_test_sizes,
            "class_names": CLASS_NAMES,
            "total_elapsed_sec": round(total_elapsed, 3),
        },
        "by_rounds": {},
    }

    for R in rounds_list:
        r_key = str(R)
        json_payload["by_rounds"][r_key] = {
            "methods": {},
            "gaps": {},
            "convergence_curves": {},
        }

        print(f"\n--- Summary at R={R} (mean±std over {len(seeds)} seeds) ---")
        header = ["method", "bal_acc"] + CLASS_NAMES
        print("| " + " | ".join(header) + " |")
        print("|" + "---|" * len(header))

        method_arrays = {}
        for m in METHODS:
            bal_arr = np.array([results[R][m][s]["final_bal_acc"] for s in seeds], dtype=float)
            rec_arr = np.stack([results[R][m][s]["final_class_recall"] for s in seeds], axis=0)  # (S, 8)
            curve_bal = np.stack([results[R][m][s]["round_bal_acc"] for s in seeds], axis=0)     # (S, R)
            curve_rec = np.stack([results[R][m][s]["round_class_recall"] for s in seeds], axis=0)  # (S, R, 8)
            elapsed_arr = [results[R][m][s]["elapsed_sec"] for s in seeds]

            method_arrays[m] = {"bal": bal_arr, "rec": rec_arr, "curve_bal": curve_bal, "curve_rec": curve_rec}

            bal_stats = summarize_array(bal_arr)
            cls_stats = {cname: summarize_array(rec_arr[:, c]) for c, cname in enumerate(CLASS_NAMES)}

            json_payload["by_rounds"][r_key]["methods"][m] = {
                "balanced_acc": bal_stats,
                "class_recall": cls_stats,
                "per_seed_balanced_acc": bal_arr.tolist(),
                "per_seed_class_recall": rec_arr.tolist(),
                "mean_elapsed_sec": float(np.mean(elapsed_arr)),
            }

            # Convergence curve per round t = 1..R (1-indexed round number in CSV, 0-indexed file round_t.json)
            curve_mean = np.nanmean(curve_bal, axis=0)
            curve_std = np.nanstd(curve_bal, axis=0, ddof=0)
            curve_cls_mean = np.nanmean(curve_rec, axis=0)  # (R, 8)
            json_payload["by_rounds"][r_key]["convergence_curves"][m] = {
                "mean_bal_acc": curve_mean.tolist(),
                "std_bal_acc": curve_std.tolist(),
                "per_seed_bal_acc": curve_bal.tolist(),
                "mean_df_recall": curve_cls_mean[:, 5].tolist(),
                "mean_vasc_recall": curve_cls_mean[:, 6].tolist(),
            }
            for t in range(R):
                curve_rows.append(
                    [R, m, t + 1, float(curve_mean[t]), float(curve_std[t])]
                    + [float(curve_bal[idx_s, t]) for idx_s in range(len(seeds))]
                )

            # Summary CSV rows
            summary_rows.append([
                R, m, "balanced_acc",
                bal_stats["mean"], bal_stats["std"], bal_stats["std_ddof1"], bal_stats["min"], bal_stats["max"],
            ])
            for cname in CLASS_NAMES:
                st = cls_stats[cname]
                summary_rows.append([
                    R, m, cname, st["mean"], st["std"], st["std_ddof1"], st["min"], st["max"],
                ])

            # Per-seed CSV rows
            for idx_s, s in enumerate(seeds):
                per_seed_rows.append(
                    [R, m, s, float(bal_arr[idx_s])] + [float(rec_arr[idx_s, c]) for c in range(N_CLASSES)]
                )

            row_cells = [m, fmt(bal_stats["mean"], bal_stats["std"])] + [
                fmt(cls_stats[cname]["mean"], cls_stats[cname]["std"]) for cname in CLASS_NAMES
            ]
            print("| " + " | ".join(row_cells) + " |")

        # Paired seed-by-seed gaps
        gap_specs = [
            ("centralized_minus_fedavg", "centralized", "fedavg"),
            ("unweighted_minus_fedavg", "unweighted", "fedavg"),
            ("centralized_minus_unweighted", "centralized", "unweighted"),
        ]
        for gap_name, lhs, rhs in gap_specs:
            d_bal = method_arrays[lhs]["bal"] - method_arrays[rhs]["bal"]
            d_rec = method_arrays[lhs]["rec"] - method_arrays[rhs]["rec"]
            bal_st = summarize_array(d_bal)
            cls_st = {cname: summarize_array(d_rec[:, c]) for c, cname in enumerate(CLASS_NAMES)}
            json_payload["by_rounds"][r_key]["gaps"][gap_name] = {
                "balanced_acc": bal_st,
                "class_recall": cls_st,
                "per_seed_balanced_acc": d_bal.tolist(),
            }
            summary_rows.append([
                R, gap_name, "balanced_acc",
                bal_st["mean"], bal_st["std"], bal_st["std_ddof1"], bal_st["min"], bal_st["max"],
            ])
            for cname in CLASS_NAMES:
                st = cls_st[cname]
                summary_rows.append([
                    R, gap_name, cname, st["mean"], st["std"], st["std_ddof1"], st["min"], st["max"],
                ])
            row_cells = [gap_name, fmt(bal_st["mean"], bal_st["std"], signed=True)] + [
                fmt(cls_st[cname]["mean"], cls_st[cname]["std"], signed=True) for cname in CLASS_NAMES
            ]
            print("| " + " | ".join(row_cells) + " |")

    # Save CSV and JSON outputs
    summary_csv = out_dir / "baselines_summary.csv"
    with open(summary_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rounds", "method_or_gap", "metric", "mean", "std", "std_ddof1", "min", "max"])
        writer.writerows(summary_rows)

    per_seed_csv = out_dir / "baselines_per_seed.csv"
    with open(per_seed_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rounds", "method", "seed", "balanced_acc"] + CLASS_NAMES)
        writer.writerows(per_seed_rows)

    curves_csv = out_dir / "convergence_curves.csv"
    with open(curves_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["max_rounds", "method", "round", "mean_bal_acc", "std_bal_acc"] + [f"seed_{s}" for s in seeds])
        writer.writerows(curve_rows)

    json_path = out_dir / "baselines.json"
    json_path.write_text(json.dumps(json_payload, indent=2))

    print(f"\nCompleted in {total_elapsed:.1f}s. Saved outputs to {out_dir}/")


if __name__ == "__main__":
    main()
