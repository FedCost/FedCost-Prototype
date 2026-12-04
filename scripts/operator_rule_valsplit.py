"""Held-out validation reading of the operator rule (run with --val-frac 0.15).
Decision and alarm use the preview on the held-out val rows (evalset 3); staleness is judged on test (evalset 0).
Thresholds: locked class tiers from operator_rule_classtau.py (docs/thesis/gecici_esik_protokolu.md)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from operator_rule_classtau import BASE, SETS
from operator_rule_report import line, outcomes
from operator_rule_sim import K, SCENARIOS, TOTAL, costly
from contract import CLASS_NAMES

VAL, TEST = 3, 0


def main():
    z = np.load(sys.argv[1] if len(sys.argv) > 1 else "results/operator_rule_val/raw.npz")
    P, T = z["preview"], z["truth"]
    assert P.shape[4] == 4, "needs a run with --val-frac > 0"
    for name, tau in SETS.items():
        print(f"\n# {name}")
        for i, s in enumerate(SCENARIOS):
            print(f"{s:7s} decide val, judge test ", line(P, T, i, VAL, TEST, tau=tau))
            print(f"{s:7s} test only (old method)  ", line(P, T, i, TEST, TEST, tau=tau))
    print("\n# class base: per center valid / stale / alarm / TP (val decision, test truth)")
    for i, s in enumerate(SCENARIOS):
        p0, t0, p1, t1 = outcomes(P, T, i, VAL, TEST, BASE, K); ok = ~p0 & ~t0
        print(s)
        for k in range(6):
            print(f"  c{k}", ok[:, k].sum(), (ok & t1)[:, k].sum(), (ok & p1)[:, k].sum(), (ok & t1 & p1)[:, k].sum())
        print("  stale classes (test)   ", dict(zip(CLASS_NAMES, costly(T[:, i, :, :, TEST], TOTAL, BASE, K)[ok].sum(0).tolist())))
        print("  alarm classes (val)    ", dict(zip(CLASS_NAMES, costly(P[:, i, :, :, VAL], TOTAL, BASE, K)[ok].sum(0).tolist())))
        print("  excluded but already costly on test at t0:", (~p0 & t0).sum())


if __name__ == "__main__":
    main()
