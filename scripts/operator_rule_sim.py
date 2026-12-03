"""Decision lifetime under a pre-specified operator rule (RQ3-Ek).

Rule (fixed before any result was seen; the same rule is used at both decision times):
  A class is "costly" if leaving center k out lowers its recall by more than TAU = 5 points
  in each of the last K = 3 rounds. The operator may exclude k only if no class is costly.
  After exclusion k stays in shadow; the decision is stale if some class becomes costly.

Timeline (one continuous federation, FedAvg, weights are carried over):
  rounds 0-14   30% of the data, all 6 centers active -> exclusion decision from the preview
  rounds 15-59  k in shadow, 15 rounds each at 50%, 75%, 100% -> rule re-applied at each stage end
Data growth scenarios: all (every center grows), only_k (only the shadow center), none (control).

Recorded per round and class (positive = class loses without k):
  preview: one-round re-aggregation with k minus without k (same math as preview.py)
  truth:   phase 1: all six minus retraining from scratch without k
           phase 2: never-excluded branch minus shadow branch
Every (seed, round, center) has its own RNG, so branches differ only by the treatment.
Eval sets: pooled test features, and two disjoint stratified halves A/B (tune on A, judge on B).
With --val-frac > 0 a stratified part of each center's train data is held out (never trained on)
and a 4th eval set "val" (pooled held-out rows) is added: decide on val, judge on test.

Usage: python scripts/operator_rule_sim.py --seeds 20
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import contract
import engine
from contract import FEAT_DIM, N_CLASSES, N_CLIENTS, load_features

TAU, K = 0.05, 3
STAGE, FRACS = 15, (0.30, 0.50, 0.75, 1.00)
P1 = STAGE
TOTAL = STAGE * len(FRACS)
SCENARIOS = ("all", "only_k", "none")
ALL = list(range(N_CLIENTS))


def nested_subsets(X, y, k, split_seed):
    """Growing subsets; the 30% one is exactly engine.subsample_client and each contains the previous."""
    n = len(y)
    rows = np.arange(n)[:, None]
    first = engine.subsample_client(rows, y, FRACS[0], split_seed, k)[0][:, 0]
    rest = np.setdiff1d(np.arange(n), first)
    rest = np.random.default_rng([split_seed, k, 1]).permutation(rest)
    order = np.concatenate([first, rest])
    out = []
    for f in FRACS:
        idx = np.sort(order[:max(1, int(round(f * n)))])
        out.append((X[idx], y[idx]))
    return out


def eval_masks(y, split_seed):
    rng = np.random.default_rng([split_seed, 777])
    a = np.zeros(len(y), bool)
    for c in range(N_CLASSES):
        idx = rng.permutation(np.where(y == c)[0])
        a[idx[:len(idx) // 2]] = True
    return [np.ones(len(y), bool), a, ~a]


def val_mask(y, frac, split_seed, k):
    """Stratified held-out mask per center; deterministic in (split_seed, k)."""
    rng = np.random.default_rng([split_seed, k, 555])
    m = np.zeros(len(y), bool)
    for c in range(N_CLASSES):
        idx = rng.permutation(np.where(y == c)[0])
        m[idx[:int(round(frac * len(idx)))]] = True
    return m


class World:
    def __init__(self, seed, split_seed, val_frac=0.0):
        self.seed = seed
        self.data, vx, vy = [], [], []
        for k in ALL:
            X, y = load_features(k, "train")
            v = val_mask(y, val_frac, split_seed, k) if val_frac > 0 else np.zeros(len(y), bool)
            vx.append(X[v]); vy.append(y[v])
            self.data.append(nested_subsets(X[~v], y[~v], k, split_seed))
        te = [load_features(k, "test") for k in ALL]
        X = np.concatenate([t[0] for t in te]); y = np.concatenate([t[1] for t in te])
        self.sets = [(X, [[(m & (y == c)) for c in range(N_CLASSES)] for m in eval_masks(y, split_seed)])]
        if val_frac > 0:
            yv = np.concatenate(vy)
            self.sets.append((np.concatenate(vx), [[yv == c for c in range(N_CLASSES)]]))

    def recall(self, W):
        out = []
        for X, cls in self.sets:
            p = engine.predict(W, X)
            out += [[(p[m] == c).mean() for c, m in enumerate(ms)] for ms in cls]
        return np.array(out)

    def local(self, W, t, stages):
        ups, sizes = {}, {}
        for k, s in stages.items():
            X, y = self.data[k][s]
            ups[k] = engine.local_train(W, X, y, rng=np.random.default_rng([self.seed, t, k]))
            sizes[k] = len(y)
        return ups, sizes

    @staticmethod
    def agg(ups, sizes, ks):
        return engine.agg_fedavg([ups[k] for k in ks], [sizes[k] for k in ks])[0]


def stage_of(scn, k_shadow, c, t):
    grows = scn == "all" or (scn == "only_k" and c == k_shadow)
    return t // STAGE if grows else 0


def branch(w, W, rounds, scn, k, train):
    """Runs a branch; every center trains. Returns final W, recalls, and leave-k previews for the given ks."""
    rec, prev, ks = [], [], (ALL if k is None else [k])
    for t in rounds:
        ups, sz = w.local(W, t, {c: stage_of(scn, k, c, t) for c in ALL})
        full = w.recall(w.agg(ups, sz, ALL))
        prev.append([full - w.recall(w.agg(ups, sz, [c for c in ALL if c != j])) for j in ks])
        W = w.agg(ups, sz, train)
        rec.append(w.recall(W))
    return W, np.array(rec), np.array(prev)


def run_seed(args):
    seed, split_seed, features, val_frac = args
    contract.FEATURES_DIR = Path(features)
    w = World(seed, split_seed, val_frac)
    W0 = np.zeros((FEAT_DIM + 1, N_CLASSES))
    W30, rec1, prev1 = branch(w, W0, range(P1), "none", None, ALL)
    shape = (len(SCENARIOS), N_CLIENTS, TOTAL, rec1.shape[1], N_CLASSES)
    preview, truth = np.zeros(shape), np.zeros(shape)
    for k in ALL:
        rest = [c for c in ALL if c != k]
        loo = branch(w, W0, range(P1), "none", k, rest)[1]
        preview[:, k, :P1] = prev1[:, k]
        truth[:, k, :P1] = rec1 - loo
    rounds = range(P1, TOTAL)
    full_cache = {s: branch(w, W30, rounds, s, None, ALL)[1] for s in ("all", "none")}
    for si, scn in enumerate(SCENARIOS):
        for k in ALL:
            rest = [c for c in ALL if c != k]
            full = full_cache[scn] if scn in full_cache else branch(w, W30, rounds, scn, k, ALL)[1]
            _, rs, ps = branch(w, W30, rounds, scn, k, rest)
            preview[si, k, P1:] = ps[:, 0]
            truth[si, k, P1:] = full - rs
    return seed, preview, truth


def costly(G, end, tau=TAU, k=K):
    """G: (..., round, class) -> (..., class); cost above tau in each of the k rounds up to `end`."""
    return (G[..., end - k:end, :] > tau).all(axis=-2)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--seeds", type=int, default=20)
    a.add_argument("--split-seed", type=int, default=42)
    a.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a.add_argument("--features", default="features")
    a.add_argument("--out", default="results/operator_rule")
    a.add_argument("--val-frac", type=float, default=0.0)
    args = a.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    P, T = [], []
    with ProcessPoolExecutor(args.jobs) as ex:
        for s, p, t in ex.map(run_seed, [(s, args.split_seed, args.features, args.val_frac) for s in range(args.seeds)]):
            P.append(p); T.append(t); print(f"seed {s} done", flush=True)
    np.savez_compressed(out / "raw.npz", preview=np.stack(P), truth=np.stack(T))
    print(f"Wrote {out / 'raw.npz'}  axes: seed, scenario{SCENARIOS}, center, round, evalset(all,A,B{',val' if args.val_frac > 0 else ''}), class")


if __name__ == "__main__":
    main()
