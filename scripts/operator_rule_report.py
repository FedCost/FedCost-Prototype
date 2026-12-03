"""Tables for operator_rule_sim.py: eligibility, staleness, alarm quality, sensitivity."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from operator_rule_sim import K, P1, SCENARIOS, STAGE, TAU, TOTAL, costly
from contract import CLASS_NAMES


def outcomes(P, T, si, ep, et, tau, k):
    """Booleans of shape (seed, center): allowed by preview, truly fine, alarm at end, truly stale at end."""
    p, t = P[:, si, :, :, ep], T[:, si, :, :, et]
    return tuple(x.any(-1) for x in (costly(p, P1, tau, k), costly(t, P1, tau, k),
                                     costly(p, TOTAL, tau, k), costly(t, TOTAL, tau, k)))


def line(P, T, si, ep=0, et=0, tau=TAU, k=K):
    p0, t0, p1, t1 = outcomes(P, T, si, ep, et, tau, k)
    el = ~p0; ok = el & ~t0
    return (f"excluded {el.sum()}/{el.size}; of these already costly in truth {(el & t0).sum()}; "
            f"validly excluded {ok.sum()} -> truly stale {(ok & t1).sum()}, alarm {(ok & p1).sum()} "
            f"| TP {(ok & t1 & p1).sum()} FN {(ok & t1 & ~p1).sum()} FP {(ok & ~t1 & p1).sum()} TN {(ok & ~t1 & ~p1).sum()}")


def main():
    z = np.load(sys.argv[1] if len(sys.argv) > 1 else "results/operator_rule/raw.npz")
    P, T = z["preview"], z["truth"]
    print("shape", P.shape)
    print("\n# Headline"); [print(s, line(P, T, i)) for i, s in enumerate(SCENARIOS)]
    for i, s in enumerate(SCENARIOS):
        print(f"\n# {s}: per center (seeds)")
        p0, t0, p1, t1 = outcomes(P, T, i, 0, 0, TAU, K); el = ~p0; ok = el & ~t0
        for k in range(6):
            print(f"c{k} excluded {el[:, k].sum()} valid {ok[:, k].sum()} stale {(ok & t1)[:, k].sum()} "
                  f"alarm {(ok & p1)[:, k].sum()} TP {(ok & t1 & p1)[:, k].sum()}")
    print("\n# Classes that make validly excluded decisions stale / alarm at end")
    for i, s in enumerate(SCENARIOS):
        p0, t0, _, _ = outcomes(P, T, i, 0, 0, TAU, K); ok = ~p0 & ~t0
        for nm, G in (("truth", T), ("preview", P)):
            c = costly(G[:, i, :, :, 0], TOTAL)[ok].sum(0)
            print(s, nm, dict(zip(CLASS_NAMES, c.tolist())))
    print("\n# Stage ends among validly excluded: truly stale / alarm (rounds 30,45,60)")
    for i, s in enumerate(SCENARIOS):
        p0, t0, _, _ = outcomes(P, T, i, 0, 0, TAU, K); ok = ~p0 & ~t0
        print(s, [(int(costly(T[:, i, :, :, 0], e).any(-1)[ok].sum()), int(costly(P[:, i, :, :, 0], e).any(-1)[ok].sum()))
                  for e in range(P1 + STAGE, TOTAL + 1, STAGE)], "of", ok.sum())
    print("\n# Classes costly at t0 (all centers, seeds): why exclusion was refused, preview")
    for k in range(6):
        print(f"c{k}", dict(zip(CLASS_NAMES, costly(P[:, 0, k, :, 0], P1).sum(0).tolist())))
    print("\n# Mean cost (points, last 3 rounds of each phase)")
    for k in range(6):
        print(f"c{k} t0 preview", (P[:, 0, k, P1-3:P1, 0].mean((0, 1)) * 100).round(1), "truth", (T[:, 0, k, P1-3:P1, 0].mean((0, 1)) * 100).round(1))
        for i, s in enumerate(SCENARIOS):
            print(f"   {s:7s} end preview", (P[:, i, k, -3:, 0].mean((0, 1)) * 100).round(1), "truth", (T[:, i, k, -3:, 0].mean((0, 1)) * 100).round(1))
    print("\n# Sensitivity")
    for i, s in enumerate(SCENARIOS):
        print(s, "decide on A, judge on B:", line(P, T, i, 1, 2))
        for tau in (.02, .03, .08, .10): print(s, f"tau={tau}:", line(P, T, i, tau=tau))
        print(s, "K=1:", line(P, T, i, k=1)); print(s, "K=5:", line(P, T, i, k=5))


if __name__ == "__main__":
    main()
