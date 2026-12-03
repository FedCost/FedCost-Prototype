"""Post-hoc checks for operator_rule_sim.py: does the alarm name the class that is truly costly?"""
import numpy as np, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from operator_rule_sim import *
from contract import CLASS_NAMES as N
z = np.load("results/operator_rule/raw.npz"); P, T = z["preview"][:, :, :, :, 0], z["truth"][:, :, :, :, 0]
for i, s in enumerate(SCENARIOS):
    ok = ~costly(P[:, i], P1).any(-1) & ~costly(T[:, i], P1).any(-1)
    p, t = costly(P[:, i], TOTAL), costly(T[:, i], TOTAL)
    a, st = p.any(-1) & ok, t.any(-1) & ok
    print(f"\n{s}: alarms {a.sum()}, some named class truly costly {(a & (p & t).any(-1)).sum()}, "
          f"all costly classes named {(a & ~(t & ~p).any(-1)).sum()}; "
          f"class-level TP {(p & t)[ok].sum()} FN {(~p & t)[ok].sum()} FP {(p & ~t)[ok].sum()}")
    print("  alarmed and another class loses >5 pts on re-admission (truth):",
          (a & costly(-T[:, i], TOTAL).any(-1)).sum())
    for k in ALL:
        if st[:, k].any():
            print(f"  c{k} of {ok[:, k].sum()} truth", dict(zip(N, t[ok[:, k], k].sum(0).tolist())),
                  "preview", dict(zip(N, p[ok[:, k], k].sum(0).tolist())),
                  "bal.acc gain %.1f pts" % (100 * T[ok[:, k], i, k, -3:].mean()))
    per = np.array([[costly(G[:, i], e).any(-1)[ok].sum() for e in range(P1 + K, TOTAL + 1)] for G in (T, P)])
    print("  stale at any round (truth, preview):", [int(np.any([costly(G[:, i], e).any(-1) for e in range(P1+K, TOTAL+1)], axis=0)[ok].sum()) for G in (T, P)],
          "| stale in last 10 checks avg", per[:, -10:].mean(1).round(1))
a = np.load("results/operator_rule/raw.npz")["preview"][:, 0, 0]
