#!/usr/bin/env python3
"""Theoretical reference numbers vs the emulator's measured results.

Every number printed here is either a closed-form/simulated prediction from
the analysis in REFERENCES.md or a value read from results/*.csv (optionally
re-measuring the uniform primary loads, which are not in the CSVs).

Sections
--------
1. Uniform-access balls-in-bins floors (binomial / multinomial model).
2. Dynamo Strategy 1 primary-arc distribution: Beta(T, (N-1)T) per node,
   compared with the token sweep in results/dynamo_tokens.csv.
3. The hard per-workload lower bound max(1/N, f_max / R) for replica-split
   busiest-drive load, compared with the workload results.
4. Movement: measured / ideal ratios for add and remove.

Usage: .venv/bin/python theory_check.py [--trials N] [--seed S]
"""

from __future__ import annotations

import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np

N_DRIVES = 24
DRIVES_PER_HOST = 4
N_HOSTS = 6
REPLICAS = 3
BLOCKS = 50_000
TOKENS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
WORKLOAD_NAMES = ["uniform", "zipf-0.7", "zipf-1.0", "zipf-1.2", "hotspot"]
FREQ_ALGOS = [
    "adaptive-rendezvous", "load-aware-rendezvous", "bounded-load-ring",
    "adaptive-crush", "hot-set-rendezvous", "greedy-load",
]


def multinomial_floor(rng, balls: int, n_bins: int, trials: int) -> tuple[float, float, float]:
    """E[max/avg], sd, and E[busiest %] for `balls` i.i.d. uniform balls."""
    vals = []
    chunk = min(trials, 20_000)
    for _ in range(max(1, trials // chunk)):
        counts = rng.multinomial(balls, np.full(n_bins, 1.0 / n_bins), size=chunk)
        vals.append(counts.max(axis=1) / (balls / n_bins))
    v = np.concatenate(vals)
    return float(v.mean()), float(v.std(ddof=1)), float(v.mean() * 100.0 / n_bins)


def host_aware_replica_floor(rng, blocks: int, replicas: int, trials: int) -> tuple[float, float, float]:
    """Replica-split floor when each block's replicas sit on distinct hosts.

    Each block picks `replicas` distinct hosts uniformly and one drive
    uniformly inside each host; total replica shares = blocks * replicas.
    """
    n = N_HOSTS * DRIVES_PER_HOST
    subsets = np.array(list(combinations(range(N_HOSTS), replicas)), dtype=np.int8)
    vals = []
    chunk = max(1, min(100, trials))
    for _ in range(max(1, trials // chunk)):
        sub = rng.integers(0, len(subsets), size=(chunk, blocks), dtype=np.int8)
        hosts = subsets[sub]  # (chunk, blocks, replicas)
        drives = hosts * DRIVES_PER_HOST + rng.integers(
            0, DRIVES_PER_HOST, size=(chunk, blocks, replicas), dtype=np.int8
        )
        counts = np.zeros((chunk, n), dtype=np.int32)
        rows = np.arange(chunk, dtype=np.int64)[:, None]
        for r in range(replicas):
            np.add.at(counts, (rows, drives[:, :, r]), 1)
        vals.append(counts.max(axis=1) / (blocks * replicas / n))
    v = np.concatenate(vals)
    return float(v.mean()), float(v.std(ddof=1)), float(v.mean() * 100.0 / n)


def dynamo_arc_floor(rng, tokens: int, n: int, trials: int) -> tuple[float, float]:
    """E[max/avg] and sd of the primary-arc shares of Strategy 1.

    With T random tokens per node, each node's arc is the sum of T spacings of
    N*T uniform points: Beta(T, (N-1)T).  For T <= 512 we simulate the joint
    Dirichlet distribution exactly; for larger T i.i.d. Beta marginals are
    accurate for the maximum.
    """
    if tokens <= 512:
        dim = n * tokens
        chunk = 200 if tokens <= 64 else 50
        vals = []
        for _ in range(max(1, trials // chunk)):
            d = rng.dirichlet(np.ones(dim, dtype=np.float64), size=chunk)
            node = d.reshape(chunk, n, tokens).sum(axis=2)
            vals.append(node.max(axis=1) * n)
        v = np.concatenate(vals)
    else:
        beta_trials = max(trials * 25, 20_000)
        a, b = tokens, (n - 1) * tokens
        v = rng.beta(a, b, size=(beta_trials, n)).max(axis=1) * n
    return float(v.mean()), float(v.std(ddof=1))


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as fh:
        return list(csv.DictReader(fh))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", type=int, default=2000, help="Monte Carlo trials for floors (default 2000)")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    out = Path(args.results)

    print("=== 1. Uniform-access balls-in-bins floors (50,000 blocks, 24 drives, R=3) ===")
    for balls, label in [(BLOCKS, "primary, 1 replica/block"), (BLOCKS * REPLICAS, "replica slots, i.i.d.")]:
        m, s, p = multinomial_floor(rng, balls, N_DRIVES, args.trials)
        print(f"{label:<28} E[max/avg] = {m:.4f} ± {s:.4f}   E[busiest] = {p:.3f} %")
    m, s, p = host_aware_replica_floor(rng, BLOCKS, REPLICAS, max(500, args.trials))
    print(f"{'replica slots, host-aware':<28} E[max/avg] = {m:.4f} ± {s:.4f}   E[busiest] = {p:.3f} %")

    print("\n=== 2. Dynamo Strategy 1 primary arcs: Beta(T,(N-1)T) vs measured ===")
    dyn = read_csv(out / "dynamo_tokens.csv")
    by = {(r["workload"], r["algorithm"], int(r["tokens_per_drive"])): r for r in dyn}
    print("| T/drive | entries | theory E[S1 primary m/a] | S1 primary measured | S3 primary measured "
          "| S1 busiest % | S3 busiest % |")
    print("|---|---|---|---|---|---|---|")
    for t in TOKENS:
        the, sd = dynamo_arc_floor(rng, t, N_DRIVES, args.trials)
        a, b = by.get(("uniform", "consistent-ring", t)), by.get(("uniform", "dynamo-balanced-ring", t))
        if a is None:
            print(f"| {t} | {N_DRIVES * t} | {the:.3f} ± {sd:.3f} | – | – | – | – |")
        else:
            print(
                f"| {t} | {a['metadata_entries']} | {the:.3f} ± {sd:.3f} "
                f"| {float(a['primary_load_max_over_avg_mean']):.3f} ± {float(a['primary_load_max_over_avg_sd']):.3f}"
                f"| {float(b['primary_load_max_over_avg_mean']):.3f} ± {float(b['primary_load_max_over_avg_sd']):.3f}"
                f"| {float(a['busiest_drive_load_pct_mean']):.2f} ± {float(a['busiest_drive_load_pct_sd']):.2f}"
                f"| {float(b['busiest_drive_load_pct_mean']):.2f} ± {float(b['busiest_drive_load_pct_sd']):.2f} |"
            )

    print("\n=== 3. Hard lower bound max(100/N, hottest/R) vs measured (busiest drive %) ===")
    from fshash import generate_preset  # local import keeps the floor-only sections dependency-free

    stat = read_csv(out / "static_balance.csv")
    sby = {(r["workload"], r["algorithm"]): r for r in stat}
    print("| workload | hottest block % | lower bound % | best frequency-aware (measured) | algorithms at the bound |")
    print("|---|---|---|---|---|")
    for w in WORKLOAD_NAMES:
        wl = generate_preset(w, BLOCKS, seed=1)
        hot = float(wl.freqs.max()) * 100.0
        lb = max(100.0 / N_DRIVES, hot / REPLICAS)
        if not stat:
            print(f"| {w} | {hot:.3f} | {lb:.3f} | – | – |")
            continue
        vals = {n: float(sby[(w, n)]["busiest_drive_load_pct_mean"]) for n in FREQ_ALGOS}
        best_name = min(vals, key=vals.get)
        at_bound = [n for n, v in vals.items() if v <= lb + 0.005]
        print(f"| {w} | {hot:.3f} | {lb:.3f} | {best_name} {vals[best_name]:.2f} | {', '.join(at_bound) or '–'} |")

    # Optional: primary floor check by re-measuring the uniform-assuming algorithms
    if stat:
        try:
            from fshash import make_cluster, run_algorithms

            names = ["modulo", "rendezvous", "statistical-rush", "crush", "consistent-ring", "dynamo-balanced-ring"]
            cluster = make_cluster(N_DRIVES, drives_per_host=DRIVES_PER_HOST, capacity=4 << 30)
            primary = {n: [] for n in names}
            busiest = {n: [] for n in names}
            for seed in range(1, 9):
                wl = generate_preset("uniform", BLOCKS, seed=seed)
                res = run_algorithms(names, cluster, wl, replicas=REPLICAS)
                for n in names:
                    m = res[n].metrics
                    primary[n].append(m["load_owner"]["max_over_avg"])
                    busiest[n].append(m["per_drive_load_replicas"].max() * 100.0)
            print("\nUniform-access measured floors (8 seeds, 50,000 blocks):")
            print(f"{'algorithm':<24}{'primary max/avg':>18}{'replica-split busiest %':>25}")
            for n in names:
                p = np.array(primary[n]); b = np.array(busiest[n])
                print(f"{n:<24}{p.mean():>10.4f} ± {p.std(ddof=1):<4.4f}{b.mean():>16.2f} ± {b.std(ddof=1):<4.2f}")
        except Exception as exc:  # pragma: no cover - optional section
            print(f"(primary re-measurement skipped: {exc})")

    print("\n=== 4. Movement: measured / ideal ===")
    topo = read_csv(out / "topology_movement.csv")
    if topo:
        tby = {(r["algorithm"], r["change"]): r for r in topo}
        algos = [n for n in dict.fromkeys(r["algorithm"] for r in topo)]
        print("| algorithm | add blocks / ideal | remove blocks / ideal | add slots / (1/(N+1)) | remove slots / (1/N) |")
        print("|---|---|---|---|---|")
        for n in algos:
            a, b = tby[(n, "add")], tby[(n, "remove")]
            print(
                f"| {n} | {float(a['blocks_moved']):.3f} / {float(a['ideal_moved']):.3f} = {float(a['blocks_moved']) / float(a['ideal_moved']):.2f}× "
                f"| {float(b['blocks_moved']):.3f} / {float(b['ideal_moved']):.3f} = {float(b['blocks_moved']) / float(b['ideal_moved']):.2f}× "
                f"| {float(a['replicas_moved']) / (1.0 / (N_DRIVES + 1)):.2f}× "
                f"| {float(b['replicas_moved']) / (1.0 / N_DRIVES):.2f}× |"
            )
    print("\nCHBL arithmetic (c = 1.02, eps = 0.02): cap = c*100/N = "
          f"{1.02 * 100.0 / N_DRIVES:.3f} %, 1/eps^2 = {1 / 0.02 ** 2:.0f}")


if __name__ == "__main__":
    main()
