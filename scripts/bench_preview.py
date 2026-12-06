#!/usr/bin/env python3
"""Reproducible latency benchmark for preview.preview_exclusion (cold and warm)."""

import argparse
import glob
import platform
import statistics
import time


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark one-round exclusion preview latency.")
    parser.add_argument("--run-id", default=None, help="Run ID under runs/ (defaults to first run with updates).")
    parser.add_argument("--round", dest="round_t", type=int, default=None, help="Round index (defaults to first saved round).")
    parser.add_argument("--client", type=int, default=0, help="Client index to exclude.")
    parser.add_argument("--iters", type=int, default=20, help="Number of warm timing iterations.")
    args = parser.parse_args()

    run_id, round_t = args.run_id, args.round_t
    if run_id is None:
        files = sorted(glob.glob("runs/*/updates/r*_c0.npy"))
        if not files:
            raise SystemExit("No runs/*/updates/r*_c0.npy found. Run `python engine.py --rounds 50 --seed 0` first.")
        run_id = files[0].split("/")[1]
        if round_t is None:
            round_t = int(files[0].split("/updates/r")[1].split("_")[0])
    elif round_t is None:
        round_t = 0

    t0 = time.perf_counter()
    import preview  # noqa: PLC0415

    preview.preview_exclusion(run_id, round_t, [args.client])
    cold_ms = (time.perf_counter() - t0) * 1000.0

    warm = []
    for _ in range(args.iters):
        t1 = time.perf_counter()
        preview.preview_exclusion(run_id, round_t, [args.client])
        warm.append((time.perf_counter() - t1) * 1000.0)

    print(
        f"run_id={run_id} round={round_t} client={args.client} iters={args.iters} "
        f"machine={platform.machine()} cold_ms={cold_ms:.1f} "
        f"warm_median_ms={statistics.median(warm):.1f} warm_min_ms={min(warm):.1f} warm_max_ms={max(warm):.1f}"
    )


if __name__ == "__main__":
    main()
