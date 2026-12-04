"""Re-reads the operator-rule results with class-specific thresholds (locked 2026-12-02,
docs/thesis/gecici_esik_protokolu.md). No new training: results/operator_rule/raw.npz only."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from operator_rule_report import line, outcomes
from operator_rule_sim import K, P1, SCENARIOS, TOTAL, costly
from contract import CLASS_NAMES

# Severity tiers: MEL/SCC high, BCC/AK medium, NV/BKL/DF/VASC low. Order follows CLASS_NAMES.
TIER = {"MEL": 0.05, "SCC": 0.05, "BCC": 0.10, "AK": 0.10, "NV": 0.20, "BKL": 0.20, "DF": 0.20, "VASC": 0.20}
BASE = np.array([TIER[c] for c in CLASS_NAMES])
SETS = {"class base (main)": BASE, "class strict 0.5x": BASE / 2, "class loose 2x": BASE * 2,
        "uniform 5 (previous)": np.full(len(CLASS_NAMES), 0.05)}


def class_counts(G, si, ok, tau):
    return dict(zip(CLASS_NAMES, costly(G[:, si, :, :, 0], TOTAL, tau, K)[ok].sum(0).tolist()))


def main():
    z = np.load(sys.argv[1] if len(sys.argv) > 1 else "results/operator_rule/raw.npz")
    P, T = z["preview"], z["truth"]
    for name, tau in SETS.items():
        print(f"\n# {name}: " + ", ".join(f"{c} {t * 100:g}" for c, t in zip(CLASS_NAMES, tau)))
        for i, s in enumerate(SCENARIOS):
            print(f"{s:7s}", line(P, T, i, tau=tau))
            print(f"{s:7s} A->B", line(P, T, i, 1, 2, tau=tau))
        if name.startswith("class base"):
            for i, s in enumerate(SCENARIOS):
                p0, t0, p1, t1 = outcomes(P, T, i, 0, 0, tau, K); ok = ~p0 & ~t0
                print(f"\n{s}: per center valid / stale / alarm / TP")
                for k in range(6):
                    print(f"  c{k}", ok[:, k].sum(), (ok & t1)[:, k].sum(), (ok & p1)[:, k].sum(), (ok & t1 & p1)[:, k].sum())
                print("  stale classes truth  ", class_counts(T, i, ok, tau))
                print("  alarm classes preview", class_counts(P, i, ok, tau))
                pc, tc = costly(P[:, i, :, :, 0], TOTAL, tau, K), costly(T[:, i, :, :, 0], TOTAL, tau, K)
                a = pc.any(-1) & ok
                print(f"  alarms {a.sum()}, a named class truly costly {(a & (pc & tc).any(-1)).sum()}, "
                      f"class TP {(pc & tc)[ok].sum()} FN {(~pc & tc)[ok].sum()} FP {(pc & ~tc)[ok].sum()}")
            print("\nrefused at t0 (preview), by class:")
            for k in range(6):
                print(f"  c{k}", dict(zip(CLASS_NAMES, costly(P[:, 0, k, :, 0], P1, tau, K).sum(0).tolist())))


if __name__ == "__main__":
    main()
