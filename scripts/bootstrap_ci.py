"""Stratified percentile bootstrap 95% confidence intervals from saved final-round updates.

Reconstructs the round-T global linear head W by re-aggregating saved client updates
`runs/<run_id>/updates/r{T}_c{k}.npy` via `engine.AGG[agg]`, verifies exact agreement
against `global_class_recall` in `runs/<run_id>/round_{T}.json`, evaluates on the pooled
test set, and computes class-stratified percentile bootstrap CIs for balanced accuracy
and per-class recall of all 8 Fed-ISIC2019 classes.

Usage:
    .venv/bin/python scripts/bootstrap_ci.py
    .venv/bin/python scripts/bootstrap_ci.py fedavg_atkNone_s0 trimmed_atkNone_s0 krum_atkNone_s0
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
from contract import CLASS_NAMES, N_CLASSES, N_CLIENTS

DEFAULT_MAIN_RUNS = [
    "fedavg_atkNone_s0",
    "trimmed_atkNone_s0",
    "krum_atkNone_s0",
    "fedavg_atk0_s0",
    "trimmed_atk0_s0",
    "krum_atk0_s0",
    "e2e_loo_c0",
    "e2e_loo_c2",
]


def load_pooled_test():
    """Loads and concatenates test features and labels across all 6 centers."""
    xs, ys = [], []
    for k in range(N_CLIENTS):
        xk, yk = contract.load_features(k, "test")
        xs.append(xk)
        ys.append(yk)
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def infer_client_sizes(meta):
    """Returns per-center training sample counts matching engine.run."""
    if "client_sizes" in meta and meta["client_sizes"] is not None:
        return [int(s) for s in meta["client_sizes"]]
    frac = float(meta.get("data_fraction", 1.0))
    split_seed = int(meta.get("split_seed", 42))
    sizes = []
    for k in range(N_CLIENTS):
        xk, yk = contract.load_features(k, "train")
        _, y_sub = engine.subsample_client(xk, yk, frac=frac, split_seed=split_seed, client_id=k)
        sizes.append(int(len(y_sub)))
    return sizes


def find_target_round(run_dir, round_t=None):
    """Finds the requested round index (or the final saved round if round_t is None)."""
    if round_t is not None:
        p = run_dir / f"round_{int(round_t)}.json"
        if not p.exists():
            raise FileNotFoundError(f"Round log not found: {p}")
        return int(round_t), p
    round_files = sorted(run_dir.glob("round_*.json"), key=lambda p: int(p.stem.split("_")[1]))
    if not round_files:
        raise FileNotFoundError(f"No round_*.json files found in {run_dir}")
    last_p = round_files[-1]
    return int(last_p.stem.split("_")[1]), last_p


def reconstruct_global_weights(run_id, round_t=None):
    """Loads round_T client updates and re-aggregates them with engine.AGG[agg]."""
    run_dir = contract.RUNS_DIR / run_id
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")
    t, round_path = find_target_round(run_dir, round_t)
    rec = json.loads(round_path.read_text(encoding="utf-8"))
    meta = rec.get("meta", {})
    agg_name = meta.get("agg") or meta.get("aggregation")
    if agg_name not in engine.AGG:
        raise ValueError(f"Unknown or missing aggregation rule {agg_name!r} in {round_path}")

    left_out = set(int(k) for k in meta.get("excluded_clients", []))
    shadow = set(int(k) for k in meta.get("shadow_clients", []))
    # Fallback check on per-client telemetry if older logs omitted meta keys
    clients_rec = rec.get("clients", {})
    for k_str, c_info in clients_rec.items():
        k = int(k_str)
        if c_info.get("shadow") is True:
            shadow.add(k)
        elif c_info.get("reason") == "left out of the coalition":
            left_out.add(k)

    active = [k for k in range(N_CLIENTS) if k not in left_out and k not in shadow]
    if not active:
        raise ValueError(f"No active clients found in {round_path}")

    updates = []
    missing = []
    for k in active:
        upd_path = run_dir / "updates" / f"r{t}_c{k}.npy"
        if not upd_path.exists():
            missing.append(str(upd_path))
        else:
            updates.append(contract.load_update(run_id, t, k))
    if missing:
        raise FileNotFoundError(
            f"Missing saved client update(s) for run {run_id!r} at round {t}: {missing}"
        )

    sizes = infer_client_sizes(meta)
    active_sizes = [sizes[k] for k in active]
    W, agg_info = engine.AGG[agg_name](updates, active_sizes)
    return W, t, rec, meta, agg_name, active, agg_info


def stratified_bootstrap_ci(y_true, y_pred, n_boot=1000, seed=0, ci=95.0):
    """Computes class-stratified percentile bootstrap CIs for balanced acc and per-class recall."""
    rng = np.random.default_rng(seed)
    alpha_lo = (100.0 - ci) / 2.0
    alpha_hi = 100.0 - alpha_lo

    boot_recalls = np.empty((n_boot, N_CLASSES), dtype=np.float64)
    point_recalls = np.empty(N_CLASSES, dtype=np.float64)
    class_counts = np.empty(N_CLASSES, dtype=np.int64)

    for c in range(N_CLASSES):
        mask = (y_true == c)
        n_c = int(np.sum(mask))
        class_counts[c] = n_c
        if n_c == 0:
            point_recalls[c] = float("nan")
            boot_recalls[:, c] = float("nan")
            continue
        correct_c = (y_pred[mask] == c).astype(np.float64)
        point_recalls[c] = float(correct_c.mean())
        sample_idx = rng.integers(0, n_c, size=(n_boot, n_c))
        boot_recalls[:, c] = correct_c[sample_idx].mean(axis=1)

    point_bal = float(np.nanmean(point_recalls))
    boot_bal = np.nanmean(boot_recalls, axis=1)

    rec_lo, rec_hi = np.percentile(boot_recalls, [alpha_lo, alpha_hi], axis=0)
    bal_lo, bal_hi = np.percentile(boot_bal, [alpha_lo, alpha_hi])

    return {
        "class_counts": class_counts.tolist(),
        "point_recalls": point_recalls.tolist(),
        "recall_ci_low": rec_lo.tolist(),
        "recall_ci_high": rec_hi.tolist(),
        "recall_ci_width": (rec_hi - rec_lo).tolist(),
        "recall_boot_std": np.std(boot_recalls, axis=0, ddof=0).tolist(),
        "point_bal_acc": point_bal,
        "bal_ci_low": float(bal_lo),
        "bal_ci_high": float(bal_hi),
        "bal_ci_width": float(bal_hi - bal_lo),
        "bal_boot_std": float(np.std(boot_bal, ddof=0)),
        "boot_recalls": boot_recalls,
    }


def evaluate_run(run_id, Xg, yg, round_t=None, n_boot=1000, seed=0, ci=95.0, atol=1e-12):
    """Reconstructs global W for run_id, verifies recall against round JSON, and runs bootstrap."""
    W, t, rec, meta, agg_name, active, _ = reconstruct_global_weights(run_id, round_t=round_t)
    y_pred = engine.predict(W, Xg)
    reconstructed = np.array(engine.class_recall(W, Xg, yg), dtype=np.float64)
    logged = np.array(rec["global_class_recall"], dtype=np.float64)
    abs_diff = np.abs(reconstructed - logged)
    max_abs_diff = float(np.nanmax(abs_diff))
    matches_logged = bool(np.allclose(reconstructed, logged, atol=atol, rtol=0.0))

    boot = stratified_bootstrap_ci(yg, y_pred, n_boot=n_boot, seed=seed, ci=ci)
    boot["run_id"] = run_id
    boot["round"] = t
    boot["agg"] = agg_name
    boot["attack"] = meta.get("attack", meta.get("attack_client"))
    boot["run_seed"] = meta.get("seed")
    boot["excluded_clients"] = sorted(int(k) for k in meta.get("excluded_clients", []))
    boot["shadow_clients"] = sorted(int(k) for k in meta.get("shadow_clients", []))
    boot["active_clients"] = active
    boot["logged_recalls"] = logged.tolist()
    boot["logged_bal_acc"] = float(np.nanmean(logged))
    boot["abs_diff_recalls"] = abs_diff.tolist()
    boot["max_abs_diff"] = max_abs_diff
    boot["matches_logged"] = matches_logged
    return boot


def main():
    parser = argparse.ArgumentParser(
        description="Compute class-stratified bootstrap 95% CIs from saved final-round updates."
    )
    parser.add_argument(
        "run_ids",
        nargs="*",
        default=DEFAULT_MAIN_RUNS,
        help="Run directory names under --runs-dir (default: main RQ1/RQ2 runs with updates).",
    )
    parser.add_argument("--round", type=int, default=None, help="Round index (default: final round).")
    parser.add_argument("--n-boot", type=int, default=1000, help="Bootstrap resamples (default: 1000).")
    parser.add_argument("--seed", type=int, default=0, help="Bootstrap RNG seed (default: 0).")
    parser.add_argument("--ci", type=float, default=95.0, help="Confidence level in percent (default: 95).")
    parser.add_argument("--features", default="features", help="Features directory (default: features).")
    parser.add_argument("--runs-dir", default="runs", help="Runs directory (default: runs).")
    parser.add_argument("--out", default="results/bootstrap", help="Output directory (default: results/bootstrap).")
    args = parser.parse_args()

    contract.FEATURES_DIR = Path(args.features)
    contract.RUNS_DIR = Path(args.runs_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    Xg, yg = load_pooled_test()
    n_total = int(len(yg))

    csv_rows = []
    json_records = []
    npz_arrays = {}

    for run_id in args.run_ids:
        res = evaluate_run(
            run_id,
            Xg,
            yg,
            round_t=args.round,
            n_boot=args.n_boot,
            seed=args.seed,
            ci=args.ci,
        )
        status = "MATCH" if res["matches_logged"] else f"MISMATCH (max_diff={res['max_abs_diff']:.3e})"
        print(
            f"{run_id:22s} | r={res['round']:2d} | {status} | "
            f"bal.acc={res['point_bal_acc']:.4f} "
            f"[{res['bal_ci_low']:.4f}, {res['bal_ci_high']:.4f}] (w={res['bal_ci_width']:.4f}) | "
            f"DF={res['point_recalls'][5]:.4f} "
            f"[{res['recall_ci_low'][5]:.4f}, {res['recall_ci_high'][5]:.4f}] (w={res['recall_ci_width'][5]:.4f}) | "
            f"VASC={res['point_recalls'][6]:.4f} "
            f"[{res['recall_ci_low'][6]:.4f}, {res['recall_ci_high'][6]:.4f}] (w={res['recall_ci_width'][6]:.4f})"
        )

        atk_str = "none" if res["attack"] is None else str(res["attack"])
        excl_str = ",".join(map(str, res["excluded_clients"])) if res["excluded_clients"] else "none"
        csv_rows.append([
            run_id,
            res["round"],
            res["agg"],
            atk_str,
            excl_str,
            res["run_seed"],
            "bal_acc",
            n_total,
            res["point_bal_acc"],
            res["bal_ci_low"],
            res["bal_ci_high"],
            res["bal_ci_width"],
            res["bal_boot_std"],
            res["logged_bal_acc"],
            abs(res["point_bal_acc"] - res["logged_bal_acc"]),
        ])
        for c, cname in enumerate(CLASS_NAMES):
            csv_rows.append([
                run_id,
                res["round"],
                res["agg"],
                atk_str,
                excl_str,
                res["run_seed"],
                cname,
                res["class_counts"][c],
                res["point_recalls"][c],
                res["recall_ci_low"][c],
                res["recall_ci_high"][c],
                res["recall_ci_width"][c],
                res["recall_boot_std"][c],
                res["logged_recalls"][c],
                res["abs_diff_recalls"][c],
            ])

        npz_arrays[run_id] = res.pop("boot_recalls")
        json_records.append(res)

    csv_path = out_dir / "bootstrap_ci_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "run_id",
            "round",
            "agg",
            "attack",
            "excluded_clients",
            "run_seed",
            "metric",
            "n_test",
            "point_est",
            "ci_low",
            "ci_high",
            "ci_width",
            "boot_std",
            "logged_est",
            "abs_diff",
        ])
        writer.writerows(csv_rows)

    json_path = out_dir / "bootstrap_ci_summary.json"
    json_path.write_text(
        json.dumps(
            {
                "n_boot": args.n_boot,
                "bootstrap_seed": args.seed,
                "ci_percent": args.ci,
                "stratified_by": "class",
                "features_dir": str(contract.FEATURES_DIR),
                "n_pooled_test": n_total,
                "class_names": CLASS_NAMES,
                "runs": json_records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    npz_path = out_dir / "bootstrap_resamples.npz"
    np.savez_compressed(npz_path, **npz_arrays)
    print(f"\nWrote {csv_path}, {json_path}, and {npz_path}")


if __name__ == "__main__":
    main()
