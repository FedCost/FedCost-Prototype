"""Generate results/rq3_preview_vs_retrain.npz for rq3_correlation.py.

For every seed s (0..19) and a FedAvg run of `--rounds` rounds with all 6 centers:
  preview[s, t, k, c] = preview_exclusion(run, round t, center k).class_costs[c]   (recall lost if k is excluded)
  retrain[s, k, c]    = V[63, s, c] - V[63 ^ (1 << k), s, c]   (exact leave-one-out, from the coalition table)
Shapes: preview (seeds, rounds, 6, 8), retrain (seeds, 6, 8). rq3_correlation.py reads preview[:, -1].

Consistency check: the last-round global recall of the FedAvg run for seed s must equal V[63, s] of the coalition
table (same seed, rounds and hyper-parameters). A mismatch means the coalition table and this run differ, e.g. the
coalitions were not re-run at the same number of rounds.

Usage (repo root, features/ present):
  python rq3_preview_vs_retrain.py --rounds 50
Smoke test on synthetic data:
  python synthetic.py
  python rq3_preview_vs_retrain.py --rounds 3 --seeds 2 --features features_synthetic --no-coalition-check
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

import contract
import engine
import preview


def exact_loo(V):
    """V: (64, n_seeds, 8) -> (n_seeds, 6, 8). Positive = recall lost when center k is removed."""
    return np.stack([V[63] - V[63 ^ (1 << k)] for k in range(6)], axis=1)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--rounds", type=int, default=50)
    a.add_argument("--seeds", type=int, default=20)
    a.add_argument("--features", default="features")
    a.add_argument("--coalition", default="reference/coalition_recall_seeds.npy")
    a.add_argument("--meta", default="reference/coalition_meta.json")
    a.add_argument("--out", default="results/rq3_preview_vs_retrain.npz")
    a.add_argument("--runs-dir", default="runs_rq3_tmp", help="temporary run folder, deleted after each seed")
    a.add_argument("--no-coalition-check", action="store_true")
    args = a.parse_args()

    contract.FEATURES_DIR = Path(args.features)
    contract.RUNS_DIR = Path(args.runs_dir)

    V = None
    if not args.no_coalition_check:
        V = np.load(args.coalition)
        meta = json.loads(Path(args.meta).read_text())
        if V.shape[1] < args.seeds:
            raise SystemExit(f"coalition table has {V.shape[1]} seeds, need {args.seeds}")
        if int(meta["rounds"]) != args.rounds:
            raise SystemExit(f"coalition_meta.json says rounds={meta['rounds']} but --rounds={args.rounds}. "
                             "Re-run the coalitions at the same number of rounds first (step 1).")

    prev = np.zeros((args.seeds, args.rounds, contract.N_CLIENTS, contract.N_CLASSES))
    t0 = time.time()
    worst = 0.0
    for s in range(args.seeds):
        run_id = f"rq3_fedavg_s{s}_r{args.rounds}"
        engine.run("fedavg", args.rounds, None, s, run_id=run_id)
        last = json.loads((contract.RUNS_DIR / run_id / f"round_{args.rounds - 1}.json").read_text())
        if V is not None:
            diff = float(np.max(np.abs(np.array(last["global_class_recall"]) - V[63, s])))
            worst = max(worst, diff)
            print(f"  seed {s}: |run - V[63]| max = {diff:.2e}")
        for t in range(args.rounds):
            for k in range(contract.N_CLIENTS):
                prev[s, t, k] = preview.preview_exclusion(run_id, t, [k])["class_costs"]
        shutil.rmtree(contract.RUNS_DIR / run_id)
        print(f"seed {s + 1}/{args.seeds} done, {(time.time() - t0) / 60:.1f} min elapsed", flush=True)
    shutil.rmtree(contract.RUNS_DIR, ignore_errors=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    if V is None:
        np.savez(args.out, preview=prev)
        print(f"\nSaved {args.out} with preview only {prev.shape} (smoke test; no retrain array).")
        return
    retrain = exact_loo(V[:, :args.seeds, :])
    np.savez(args.out, preview=prev, retrain=retrain)
    print(f"\nSaved {args.out}: preview {prev.shape}, retrain {retrain.shape}")
    print(f"Largest |run - V[63]| over all seeds: {worst:.2e} (should be ~0; if not, seeds or hyper-parameters differ)")


if __name__ == "__main__":
    main()
