#!/usr/bin/env python3
"""Run the static emulator experiments and write tables + plots to results/.

Experiments
-----------
1. workloads        : every algorithm on five access distributions — uniform,
                      Zipf 0.7, Zipf 1.0, Zipf 1.2 and YCSB hotspot (20/80) —
                      averaged over several seeds. Both values
                      behind the imbalance comparison are reported: busiest
                      drive's share of all accesses vs the equal per-drive
                      share, and stored bytes on the most-overfilled drive vs
                      the fair per-drive bytes. Charts are split into
                      load-oblivious algorithms (uniform-assuming) and
                      frequency-aware algorithms.
2. topology change  : add one drive / remove one drive, measure the fraction
                      of blocks whose replica set must change, compared with
                      the drive-level ideal R/(N+1) and R/N.
3. heterogeneous    : drives of capacities 1..k TiB inside every host (equal
                      host totals), at skew 0 and skew 1, averaged over
                      several seeds.
4. Dynamo story     : Strategy 1 (classic ring, T vnodes per drive) vs
                      Strategy 3 (balanced ring, Q = N * T equal partitions)
                      while sweeping T, comparing primary and replica-split
                      load, metadata entries and build / lookup time.
5. block-load plots : the five initial block-frequency distributions and the
                      per-drive access-load distributions.

Usage:  python run_experiments.py [--quick] [--blocks N] [--out results]
"""

from __future__ import annotations

import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from fshash import (
    generate_preset,
    generate_workload,
    make_cluster,
    movement_table,
    placement_metrics,
    run_algorithms,
    topology_experiment,
)
from fshash.algorithms import ConsistentHashRing, DynamoBalancedRing

# ---------------------------------------------------------------------------
# algorithm groups (the basis of the separate charts)
# ---------------------------------------------------------------------------
#: Uniform-assuming (load-oblivious) algorithms: placement depends only on key,
#: capacity weight and topology, never on how often a block is accessed.  The
#: Dynamo Strategy 3 balanced ring is included here because it assumes uniform
#: access too; Dynamo Strategy 1 (consistent-ring) is shown only in the Dynamo
#: story charts.
UNIFORM_ALGORITHMS = [
    "modulo",
    "rendezvous",
    "statistical-rush",
    "crush",
    "dynamo-balanced-ring",
]

#: The Dynamo story compares both strategies (see dynamo_sweep_experiment).
DYNAMO_ALGORITHMS = ["consistent-ring", "dynamo-balanced-ring"]

#: Frequency-aware algorithms: all take the access-frequency vector into account.
FREQUENCY_ALGORITHMS = [
    "adaptive-rendezvous",
    "load-aware-rendezvous",
    "bounded-load-ring",
    "adaptive-crush",
    "hot-set-rendezvous",
    "greedy-load",
]

#: Everything, in the order used for the CSV tables and console output.
#: (balanced ring is in the uniform-assuming group; consistent ring only in Dynamo)
ALGO_ORDER = UNIFORM_ALGORITHMS + FREQUENCY_ALGORITHMS + ["consistent-ring"]

PRETTY = {
    "modulo": "modulo (baseline)",
    "rendezvous": "rendezvous / HRW",
    "statistical-rush": "statistical / RUSH-T",
    "crush": "CRUSH (straw2)",
    "consistent-ring": "consistent ring (Dynamo Strategy 1)",
    "dynamo-balanced-ring": "balanced ring (Dynamo Strategy 3)",
    "adaptive-rendezvous": "adaptive HRW (reweight)",
    "load-aware-rendezvous": "load-aware HRW (power of 6)",
    "bounded-load-ring": "bounded-load ring (CHBL)",
    "adaptive-crush": "adaptive CRUSH (reweight)",
    "hot-set-rendezvous": "hot-set HRW (top 5 %)",
    "greedy-load": "greedy LPT (global)",
}

PLOT_LABELS = {
    "modulo": "modulo",
    "rendezvous": "rendezvous\n/ HRW",
    "statistical-rush": "RUSH-T",
    "crush": "CRUSH\n(straw2)",
    "consistent-ring": "ring\n(Dynamo S1)",
    "dynamo-balanced-ring": "balanced\nring (S3)",
    "adaptive-rendezvous": "adaptive\nHRW",
    "load-aware-rendezvous": "load-aware\nHRW",
    "bounded-load-ring": "bounded-load\nring (CHBL)",
    "adaptive-crush": "adaptive\nCRUSH",
    "hot-set-rendezvous": "hot-set\nHRW (5 %)",
    "greedy-load": "greedy LPT\n(global)",
}

COLORS = {
    "modulo": "#9e9e9e",
    "rendezvous": "#2ca02c",
    "statistical-rush": "#9467bd",
    "crush": "#ff7f0e",
    "consistent-ring": "#1f77b4",
    "dynamo-balanced-ring": "#8c564b",
    "adaptive-rendezvous": "#d62728",
    "load-aware-rendezvous": "#17becf",
    "bounded-load-ring": "#e377c2",
    "adaptive-crush": "#8c564b",
    "hot-set-rendezvous": "#bcbd22",
    "greedy-load": "#4d4d4d",
}

#: (file stem, group title, algorithms) for the split charts.
PLOT_GROUPS = [
    ("uniform", "uniform-assuming algorithms", UNIFORM_ALGORITHMS),
    ("frequency", "frequency-aware algorithms", FREQUENCY_ALGORITHMS),
]

GIB = 1 << 30
HETERO_SKEWS = (0.0, 1.0)

#: Order of the workloads in the comparison experiment (also the bar order).
WORKLOAD_NAMES = ["uniform", "zipf-0.7", "zipf-1.0", "zipf-1.2", "hotspot"]
WORKLOAD_TITLES = {
    "uniform": "uniform (base)",
    "zipf-0.7": "Zipf 0.7 (skewed, Dynamo's regime)",
    "zipf-1.0": "Zipf 1.0 (skewed)",
    "zipf-1.2": "Zipf 1.2 (extreme skew)",
    "hotspot": "YCSB hotspot (20 % of blocks get 80 % of accesses)",
}
WORKLOAD_TICKS = ["unif", "0.7", "1.0", "1.2", "hot"]
WORKLOAD_CAPTION = (
    "bars inside every group (light -> dark): uniform, Zipf 0.7, Zipf 1.0, "
    "Zipf 1.2, hotspot 80/20"
)

#: Dynamo token sweep: T vnodes per drive for Strategy 1 and Q = N * T equal
#: partitions for Strategy 3, i.e. the same number of entries per drive.
DYNAMO_TOKENS_PER_DRIVE = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
DYNAMO_WORKLOADS = ("uniform", "zipf-1.0")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="smaller run for a smoke test")
    ap.add_argument("--blocks", type=int, default=None, help="number of blocks")
    ap.add_argument("--drives", type=int, default=24, help="number of drives")
    ap.add_argument("--drives-per-host", type=int, default=4)
    ap.add_argument("--replicas", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workload-seeds", type=int, default=None,
                    help="number of seeds averaged in the workload experiment (default 8, or 2 with --quick)")
    ap.add_argument("--hetero-seeds", type=int, default=None,
                    help="number of seeds averaged in the heterogeneous-drive experiment "
                         "(default 10, or 3 with --quick)")
    ap.add_argument("--dynamo-seeds", type=int, default=None,
                    help="number of seeds averaged in the Dynamo token sweep (default 8, or 2 with --quick)")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    if args.blocks is None:
        args.blocks = 20_000 if args.quick else 50_000
    if args.workload_seeds is None:
        args.workload_seeds = 2 if args.quick else 8
    if args.hetero_seeds is None:
        args.hetero_seeds = 3 if args.quick else 10
    if args.dynamo_seeds is None:
        args.dynamo_seeds = 2 if args.quick else 8
    return args


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _sd(a) -> float:
    a = np.asarray(a, dtype=float)
    return float(a.std(ddof=1)) if len(a) > 1 else 0.0


# ---------------------------------------------------------------------------
# 1. workload comparison
# ---------------------------------------------------------------------------
def workload_experiment(cluster, n_blocks, seeds, out_dir, replicas=3):
    """Run every algorithm on every workload preset, averaged over seeds.

    For each placement both sides of each comparison are recorded:
      * access load: busiest drive's share of all accesses (replica-split, %)
        and the equal per-drive share 100/N %;
      * stored bytes: bytes on the most-overfilled drive (GiB) and the fair
        per-drive share (total stored bytes / N).
    """
    seeds = list(seeds)
    if not seeds:
        raise ValueError("at least one seed is required")
    equal_share_pct = 100.0 / cluster.n_drives

    print(f"\n=== workload concentration ({n_blocks} blocks, seed {seeds[0]}) ===")
    print(f"{'workload':<10}{'hottest block':>15}{'top 100':>10}{'top 1%':>9}{'top 10%':>9}{'top 20%':>9}")
    for wname in WORKLOAD_NAMES:
        conc = generate_preset(wname, n_blocks, seed=seeds[0]).concentration()
        print(
            f"{wname:<10}{conc['hottest_block'] * 100:>14.2f}%{conc['top_100'] * 100:>9.1f}%"
            f"{conc['top_1pct'] * 100:>8.1f}%{conc['top_10pct'] * 100:>8.1f}%{conc['top_20pct'] * 100:>8.1f}%"
        )

    keys = ("load", "load_ratio", "gini", "bytes", "fair", "bytes_ratio")
    raw = {w: {n: {k: [] for k in keys} for n in ALGO_ORDER} for w in WORKLOAD_NAMES}
    profiles = None
    dist_rows: list[dict] = []

    for seed in seeds:
        for wname in WORKLOAD_NAMES:
            wl = generate_preset(wname, n_blocks, seed=seed)
            results = run_algorithms(ALGO_ORDER, cluster, wl, replicas=replicas)
            for name in ALGO_ORDER:
                m = results[name].metrics
                load_pct = m["per_drive_load_replicas"] * 100.0
                bytes_gib = m["per_drive_bytes"] / GIB
                r = raw[wname][name]
                r["load"].append(float(load_pct.max()))
                r["load_ratio"].append(float(load_pct.max() / equal_share_pct))
                r["gini"].append(float(m["load_replicas"]["gini"]))
                r["bytes"].append(float(bytes_gib.max()))
                r["fair"].append(float(bytes_gib.mean()))
                r["bytes_ratio"].append(float(bytes_gib.max() / bytes_gib.mean()))
                for drive_id, share in enumerate(load_pct):
                    dist_rows.append({
                        "workload": wname,
                        "algorithm": name,
                        "seed": int(seed),
                        "drive_id": drive_id,
                        "load_share_pct": round(float(share), 4),
                        "load_over_fair": round(float(share / equal_share_pct), 4),
                    })
                if seed == seeds[0] and wname == "zipf-1.0":
                    load = m["per_drive_load_replicas"]
                    profiles = profiles or {}
                    profiles[name] = (load / load.mean(), m["load_replicas"])

    rows: list[dict] = []
    for wname in WORKLOAD_NAMES:
        print(
            f"\n=== workload: {WORKLOAD_TITLES[wname]} — {n_blocks} blocks, "
            f"{cluster.n_drives} drives, R={replicas}, {len(seeds)} seeds (mean ± sd) ==="
        )
        print(
            f"{'algorithm':<24}{'busiest drive %':>17}{'equal %':>9}{'ratio':>14}"
            f"{'gini':>14}{'worst drive GiB':>18}{'fair GiB':>9}"
        )
        print("-" * 105)
        for name in ALGO_ORDER:
            r = {k: np.array(v, dtype=float) for k, v in raw[wname][name].items()}
            row = {
                "workload": wname,
                "algorithm": name,
                "seeds": len(seeds),
                "busiest_drive_load_pct_mean": round(float(r["load"].mean()), 4),
                "busiest_drive_load_pct_sd": round(_sd(r["load"]), 4),
                "equal_share_pct": round(equal_share_pct, 4),
                "load_ratio_mean": round(float(r["load_ratio"].mean()), 4),
                "load_ratio_sd": round(_sd(r["load_ratio"]), 4),
                "load_gini_mean": round(float(r["gini"].mean()), 4),
                "load_gini_sd": round(_sd(r["gini"]), 4),
                "worst_drive_bytes_gib_mean": round(float(r["bytes"].mean()), 4),
                "worst_drive_bytes_gib_sd": round(_sd(r["bytes"]), 4),
                "fair_drive_bytes_gib_mean": round(float(r["fair"].mean()), 4),
                "fair_drive_bytes_gib_sd": round(_sd(r["fair"]), 4),
                "bytes_ratio_mean": round(float(r["bytes_ratio"].mean()), 4),
                "bytes_ratio_sd": round(_sd(r["bytes_ratio"]), 4),
            }
            rows.append(row)
            print(
                f"{name:<24}{row['busiest_drive_load_pct_mean']:>10.2f} ±{row['busiest_drive_load_pct_sd']:<4.2f}"
                f"{row['equal_share_pct']:>9.2f}"
                f"{row['load_ratio_mean']:>8.2f} ±{row['load_ratio_sd']:<4.2f}"
                f"{row['load_gini_mean']:>8.4f} ±{row['load_gini_sd']:<6.4f}"
                f"{row['worst_drive_bytes_gib_mean']:>11.2f} ±{row['worst_drive_bytes_gib_sd']:<4.2f}"
                f"{row['fair_drive_bytes_gib_mean']:>9.2f}"
            )
    print("\n  busiest drive % : replica-split access share of the busiest drive (equal share = 100/N)")
    print("  worst drive GiB : stored bytes on the drive that is furthest above its fair bytes share")
    write_csv(out_dir / "static_balance.csv", rows)
    write_csv(out_dir / "load_distributions.csv", dist_rows)
    return rows, profiles, dist_rows


# ---------------------------------------------------------------------------
# 2. topology change
# ---------------------------------------------------------------------------
def topology_run(cluster, n_blocks, seed, out_dir, replicas=3):
    wl = generate_workload(n_blocks, skew=0.5, seed=seed)
    rows = topology_experiment(ALGO_ORDER, cluster, wl, replicas=replicas)
    print("\n=== data movement when one drive is added / removed (Zipf skew=0.5) ===")
    print(movement_table(rows))
    write_csv(out_dir / "topology_movement.csv", rows)
    return rows


# ---------------------------------------------------------------------------
# 3. heterogeneous drives
# ---------------------------------------------------------------------------
def heterogeneous_experiment(n_drives, drives_per_host, n_blocks, seeds, out_dir, replicas=3):
    """Drive weights are exercised: capacities 1..k TiB in every host.

    All hosts have the same total capacity (so host-aware replica placement
    does not mask the drive weights), but drives inside a host differ by up
    to k times, and weight defaults to capacity.

    Every seed's workload is placed by every algorithm. Instead of a single
    ratio, both values behind each comparison are recorded:

      * stored bytes per drive, actual vs capacity-fair (weight share of all
        stored bytes), averaged within each drive-capacity class (all drives
        of 1 TiB, 2 TiB, ...). Averaging by class avoids the "worst drive
        changes capacity class from seed to seed" noise that a worst-drive
        statistic has for heterogeneous drives.
      * replica-split access load: busiest drive's share of all accesses
        (replica-split) and the equal per-drive share 100/N %, in % points.

    All values are reported as mean +/- sample standard deviation over seeds.
    """
    capacities = [(1 + (i % drives_per_host)) * (1 << 40) for i in range(n_drives)]
    cluster = make_cluster(n_drives, drives_per_host=drives_per_host, capacities=capacities)
    weight_share = cluster.weights / cluster.total_weight
    class_tib = np.rint(cluster.capacities / float(1 << 40)).astype(int)
    classes = sorted(set(class_tib.tolist()))
    equal_share_pct = 100.0 / cluster.n_drives
    seeds = list(seeds)
    if not seeds:
        raise ValueError("at least one seed is required")

    bytes_rows: list[dict] = []
    load_rows: list[dict] = []

    for skew in HETERO_SKEWS:
        per_seed: dict[str, dict] = {
            name: {"bytes": {k: [] for k in classes}, "fair": {k: [] for k in classes},
                   "load": [], "load_ratio": [], "load_gini": []}
            for name in ALGO_ORDER
        }
        for seed in seeds:
            wl = generate_workload(n_blocks, skew=skew, seed=seed)
            results = run_algorithms(ALGO_ORDER, cluster, wl, replicas=replicas)
            for name in ALGO_ORDER:
                m = results[name].metrics
                total_bytes = float(m["per_drive_bytes"].sum())
                fair_bytes = weight_share * total_bytes
                d = per_seed[name]
                for k in classes:
                    mask = class_tib == k
                    d["bytes"][k].append(float(m["per_drive_bytes"][mask].mean()) / GIB)
                    d["fair"][k].append(float(fair_bytes[mask].mean()) / GIB)
                load_pct = m["per_drive_load_replicas"] * 100.0
                d["load"].append(float(load_pct.max()))
                d["load_ratio"].append(float(load_pct.max() / equal_share_pct))
                d["load_gini"].append(float(m["load_replicas"]["gini"]))

        print(
            f"\n=== heterogeneous drives: capacities 1..{drives_per_host} TiB per host, "
            f"equal host totals, Zipf skew={skew}, {len(seeds)} seeds (mean ± sd) ==="
        )
        print("\nStored bytes per drive (GiB): actual vs capacity-fair, mean over drives of each capacity class")
        print("algorithm               " + "".join(f"{f'{k} TiB':>22}" for k in classes))
        print("-" * (24 + 22 * len(classes)))
        for name in ALGO_ORDER:
            d = per_seed[name]
            cells = []
            for k in classes:
                a = np.array(d["bytes"][k])
                f = np.array(d["fair"][k])
                ratio = float((a / f).mean())
                bytes_rows.append({
                    "skew": skew, "algorithm": name, "seeds": len(seeds), "drive_tib": k,
                    "bytes_gib_mean": round(float(a.mean()), 4), "bytes_gib_sd": round(_sd(a), 4),
                    "fair_gib_mean": round(float(f.mean()), 4), "fair_gib_sd": round(_sd(f), 4),
                    "fill_ratio_mean": round(ratio, 4),
                    "fill_ratio_sd": round(_sd(a / f), 4),
                })
                cells.append(f"{a.mean():6.1f}±{_sd(a):<4.1f} vs {f.mean():5.1f} ({ratio:5.2f})")
            print(f"{name:<24}" + "".join(f"{c:>22}" for c in cells))

        print("\nAccess load (replica-split, % of all accesses): busiest drive vs equal per-drive share")
        print(f"{'algorithm':<24}{'busiest drive %':>18}{'equal share %':>16}{'ratio':>16}{'load gini':>16}")
        print("-" * 90)
        for name in ALGO_ORDER:
            d = per_seed[name]
            a = np.array(d["load"])
            r = np.array(d["load_ratio"])
            g = np.array(d["load_gini"])
            load_rows.append({
                "skew": skew, "algorithm": name, "seeds": len(seeds),
                "busiest_drive_load_pct_mean": round(float(a.mean()), 4),
                "busiest_drive_load_pct_sd": round(_sd(a), 4),
                "equal_share_pct": round(equal_share_pct, 4),
                "load_ratio_mean": round(float(r.mean()), 4), "load_ratio_sd": round(_sd(r), 4),
                "load_gini_mean": round(float(g.mean()), 4), "load_gini_sd": round(_sd(g), 4),
            })
            print(
                f"{name:<24}{a.mean():>11.2f} ±{_sd(a):<4.2f}{equal_share_pct:>16.2f}"
                f"{r.mean():>11.2f} ±{_sd(r):<4.2f}{g.mean():>10.4f} ±{_sd(g):<6.4f}"
            )

    write_csv(out_dir / "heterogeneous_bytes.csv", bytes_rows)
    write_csv(out_dir / "heterogeneous_load.csv", load_rows)
    return bytes_rows, load_rows


# ---------------------------------------------------------------------------
# 4. Dynamo Strategy 1 vs Strategy 3 token / partition sweep
# ---------------------------------------------------------------------------
def dynamo_sweep_experiment(cluster, n_blocks, seeds, out_dir, replicas=3):
    """Sweep tokens per drive T for both Dynamo strategies at equal metadata.

    Strategy 1 is `ConsistentHashRing(vnodes_per_drive=T)`; Strategy 3 is
    `DynamoBalancedRing(partitions=N*T)`.  Both then hold the same number of
    token / owner entries per drive (T) and the same total metadata entries
    (N*T), which is the fair comparison of Dynamo's Figure 8.
    """
    seeds = list(seeds)
    if not seeds:
        raise ValueError("at least one seed is required")
    n = cluster.n_drives
    workloads = {
        w: [generate_preset(w, n_blocks, seed=s) for s in seeds] for w in DYNAMO_WORKLOADS
    }
    rows: list[dict] = []

    print("\n=== Dynamo Strategy 1 (ring) vs Strategy 3 (balanced ring), token / partition sweep ===")
    print(f"T = vnodes per drive (S1) = partitions per drive (S3); Q = {n} * T; "
          f"{len(seeds)} seeds, {n_blocks} blocks, R={replicas}")

    for tokens in DYNAMO_TOKENS_PER_DRIVE:
        t0 = time.perf_counter()
        ring = ConsistentHashRing(cluster, vnodes_per_drive=tokens)
        ring_build = time.perf_counter() - t0
        t0 = time.perf_counter()
        balanced = DynamoBalancedRing(cluster, partitions=tokens * n)
        bal_build = time.perf_counter() - t0
        variants = [
            ("consistent-ring", ring, ring_build, int(ring._n_ring)),
            ("dynamo-balanced-ring", balanced, bal_build, int(balanced.n_partitions)),
        ]
        for wname in DYNAMO_WORKLOADS:
            for name, alg, build_s, entries in variants:
                recs = []
                for wl in workloads[wname]:
                    t0 = time.perf_counter()
                    placement = alg.place(wl.keys, replicas)
                    place_s = time.perf_counter() - t0
                    m = placement_metrics(placement, cluster, wl.sizes, wl.freqs)
                    recs.append({
                        "busiest": float(m["per_drive_load_replicas"].max() * 100.0),
                        "primary": float(m["load_owner"]["max_over_avg"]),
                        "gini": float(m["load_replicas"]["gini"]),
                        "bytes": float(m["per_drive_bytes"].max() / GIB),
                        "place_ms": place_s * 1000.0,
                    })
                arr = {k: np.array([r[k] for r in recs]) for k in recs[0]}
                rows.append({
                    "workload": wname,
                    "algorithm": name,
                    "tokens_per_drive": int(tokens),
                    "metadata_entries": int(entries),
                    "entries_per_drive": round(entries / n, 3),
                    "seeds": len(seeds),
                    "busiest_drive_load_pct_mean": round(float(arr["busiest"].mean()), 4),
                    "busiest_drive_load_pct_sd": round(_sd(arr["busiest"]), 4),
                    "primary_load_max_over_avg_mean": round(float(arr["primary"].mean()), 4),
                    "primary_load_max_over_avg_sd": round(_sd(arr["primary"]), 4),
                    "load_gini_mean": round(float(arr["gini"].mean()), 4),
                    "load_gini_sd": round(_sd(arr["gini"]), 4),
                    "worst_drive_bytes_gib_mean": round(float(arr["bytes"].mean()), 4),
                    "worst_drive_bytes_gib_sd": round(_sd(arr["bytes"]), 4),
                    "build_time_s": round(float(build_s), 5),
                    "place_time_ms_mean": round(float(arr["place_ms"].mean()), 3),
                    "place_time_ms_sd": round(_sd(arr["place_ms"]), 3),
                })

    for wname in DYNAMO_WORKLOADS:
        print(f"\n{wname}: busiest drive % (replica-split) and primary max/avg, mean ± sd over {len(seeds)} seeds")
        print(f"{'T/drive':>8}{'entries':>9} | {'S1 busiest %':>15}{'S1 primary':>12}{'S1 gini':>9}"
              f" | {'S3 busiest %':>15}{'S3 primary':>12}{'S3 gini':>9} | {'S1 build':>9}{'S3 build':>9}{'place ms':>9}")
        for tokens in DYNAMO_TOKENS_PER_DRIVE:
            cells = []
            for name in ("consistent-ring", "dynamo-balanced-ring"):
                r = next(x for x in rows
                         if x["workload"] == wname and x["algorithm"] == name
                         and x["tokens_per_drive"] == tokens)
                cells.append(r)
            a, b = cells
            print(
                f"{tokens:>8}{a['metadata_entries']:>9} | "
                f"{a['busiest_drive_load_pct_mean']:>6.2f} ±{a['busiest_drive_load_pct_sd']:<4.2f}"
                f"{a['primary_load_max_over_avg_mean']:>7.3f} ±{a['primary_load_max_over_avg_sd']:<4.2f}"
                f"{a['load_gini_mean']:>9.4f} | "
                f"{b['busiest_drive_load_pct_mean']:>6.2f} ±{b['busiest_drive_load_pct_sd']:<4.2f}"
                f"{b['primary_load_max_over_avg_mean']:>7.3f} ±{b['primary_load_max_over_avg_sd']:<4.2f}"
                f"{b['load_gini_mean']:>9.4f} | "
                f"{a['build_time_s']:>8.4f}s{b['build_time_s']:>8.4f}s"
                f"{a['place_time_ms_mean']:>7.1f}ms"
            )

    write_csv(out_dir / "dynamo_tokens.csv", rows)
    return rows


# ---------------------------------------------------------------------------
# plotting helpers
# ---------------------------------------------------------------------------
def _group_legend_handles(algos, ideal_label: str):
    from matplotlib.patches import Patch

    handles = [Patch(facecolor="#d9d9d9", edgecolor="black", hatch="///", linewidth=0.5, label=ideal_label)]
    handles += [Patch(facecolor=COLORS[n], edgecolor="black", linewidth=0.4, label=PRETTY[n]) for n in algos]
    return handles


def _draw_grouped_bars(ax, algos, ideal_values, actual_by_algo, sd_by_algo, minor_labels, minor_caption,
                       ymax, ideal_grays, value_fmt="{:.1f}", label_fontsize=6.0):
    """Draw 1 + len(algos) groups: striped ideal group first, then one per algorithm.

    ideal_values: one value per bar (length = number of series).
    actual_by_algo / sd_by_algo: algorithm -> list of values/sds, one per series.
    Bars inside a group are shaded light -> dark in series order.
    """
    n_series = len(ideal_values)
    group_w, inner_gap = 0.90, 0.05
    bw = (group_w - inner_gap * (n_series - 1)) / n_series
    centres = np.arange(1 + len(algos), dtype=float)
    alphas = np.linspace(0.42, 1.0, n_series)
    if len(ideal_grays) == 1:
        ideal_grays = ideal_grays * n_series

    def bar_x(gi, si):
        return centres[gi] - group_w / 2 + si * (bw + inner_gap) + bw / 2

    minor = []
    for si, v in enumerate(ideal_values):
        x = bar_x(0, si)
        ax.bar(x, v, bw, color=ideal_grays[si], edgecolor="black", linewidth=0.45, hatch="///")
        ax.text(x, v + ymax * 0.012, value_fmt.format(v), ha="center", va="bottom",
                fontsize=label_fontsize)
        minor.append(x)
    for gi, name in enumerate(algos, start=1):
        for si, v in enumerate(actual_by_algo[name]):
            e = float(sd_by_algo[name][si])
            x = bar_x(gi, si)
            ax.bar(x, v, bw, yerr=e, capsize=1.4, color=COLORS[name], alpha=float(alphas[si]),
                   edgecolor="black", linewidth=0.4)
            ax.text(x, v + e + ymax * 0.012, value_fmt.format(v), ha="center", va="bottom",
                    fontsize=label_fontsize)
            minor.append(x)

    major = [float(c) for c in centres]
    ax.set_xlim(centres[0] - 0.55, centres[-1] + 0.55)
    ax.set_ylim(0, ymax * 1.16)
    ax.set_xticks(major)
    ax.set_xticklabels([])
    # Keep every workload label even when a minor tick falls close to a
    # group-centre major tick (otherwise matplotlib drops it as "overlapping").
    ax.xaxis.remove_overlapping_locs = False
    ax.set_xticks(minor, minor=True)
    ax.set_xticklabels(minor_labels, minor=True, fontsize=6.2)
    ax.tick_params(axis="x", which="major", length=0)
    ax.tick_params(axis="x", which="minor", length=0)
    ax.set_xlabel(f"groups: striped = ideal, then one group per algorithm — {minor_caption}",
                  fontsize=8, labelpad=8)


def _setup_mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "axes.grid.axis": "y",
    })
    return plt


def make_workload_plots(rows, profiles, out_dir, n_drives):
    """Split workload charts + per-drive profiles (uniform vs frequency-aware)."""
    plt = _setup_mpl()
    by = {(r["workload"], r["algorithm"]): r for r in rows}
    n_seeds = int(rows[0]["seeds"])
    tick_lookup = dict(zip(WORKLOAD_NAMES, WORKLOAD_TICKS))
    n_bars_in_group = len(WORKLOAD_NAMES)

    def workload_chart(filename, algos, value_col, sd_col, ideal_of, ylabel, suptitle, legend_label):
        n_groups = 1 + len(algos)
        minor = [tick_lookup[w] for _ in range(n_groups) for w in WORKLOAD_NAMES]
        fig, ax = plt.subplots(figsize=(max(11.5, 1.95 * n_groups + 4.5), 6.7))
        ideal = [ideal_of(by[(w, algos[0])]) for w in WORKLOAD_NAMES]
        actual = {n: [by[(w, n)][value_col] for w in WORKLOAD_NAMES] for n in algos}
        sds = {n: [by[(w, n)][sd_col] for w in WORKLOAD_NAMES] for n in algos}
        ymax = max(max(a + e for a, e in zip(actual[n], sds[n])) for n in algos)
        ymax = max(ymax, max(ideal))
        handles = _group_legend_handles(algos, legend_label.format(ideal=ideal[0]))
        _draw_grouped_bars(
            ax, algos, ideal, actual, sds, minor, WORKLOAD_CAPTION, ymax, ideal_grays=["#d9d9d9"],
        )
        ax.set_ylabel(ylabel)
        ncol = 5 if len(handles) <= 5 else 4
        fig.legend(handles=handles, ncol=ncol, loc="upper center", bbox_to_anchor=(0.5, 0.925),
                   fontsize=8, frameon=False, columnspacing=1.2, handlelength=1.6)
        fig.suptitle(
            suptitle.replace("{n_seeds}", str(n_seeds))
            .replace("{n_bars}", str(n_bars_in_group))
            .replace("{n_groups}", str(n_groups)),
            fontsize=12, y=0.995,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.825))
        fig.savefig(out_dir / filename)
        plt.close(fig)

    for gname, group_title, algos in PLOT_GROUPS:
        workload_chart(
            f"{gname}_load.png", algos,
            "busiest_drive_load_pct_mean", "busiest_drive_load_pct_sd",
            lambda r: r["equal_share_pct"],
            "busiest drive's share of all accesses (%)",
            f"{group_title}: access load across workloads — busiest drive (replica-split, % of all accesses)\n"
            "{n_groups} groups — ideal first, then one group per algorithm; every group has {n_bars} bars "
            "(workloads, light → dark), mean ± sd over {n_seeds} seeds",
            "ideal (striped): equal share per drive = {ideal:.2f} %",
        )
        workload_chart(
            f"{gname}_bytes.png", algos,
            "worst_drive_bytes_gib_mean", "worst_drive_bytes_gib_sd",
            lambda r: r["fair_drive_bytes_gib_mean"],
            "stored bytes on the most-overfilled drive (GiB)",
            f"{group_title}: stored bytes across workloads — most-overfilled drive\n"
            "{n_groups} groups — ideal first, then one group per algorithm; every group has {n_bars} bars "
            "(workloads, light → dark), mean ± sd over {n_seeds} seeds",
            "ideal (striped): fair bytes per drive = {ideal:.1f} GiB",
        )

    # ---- per-drive load profiles at Zipf 1.0 (first seed), split by group ----
    if profiles:
        drives = np.arange(n_drives)
        for gname, group_title, algos in PLOT_GROUPS:
            shown = [n for n in algos if n in profiles]
            ncol = 4 if len(shown) > 4 else len(shown)
            nrow = int(np.ceil(len(shown) / ncol))
            fig, axes = plt.subplots(nrow, ncol, figsize=(3.8 * ncol, 3.0 * nrow),
                                     sharey=True, squeeze=False)
            axes = axes.ravel()
            y_hi = max(1.25, max(float(profiles[n][0].max()) for n in shown)) * 1.08
            for ax, name in zip(axes, shown):
                share, stats = profiles[name]
                ax.bar(drives, share, color=COLORS[name], width=0.85)
                ax.axhline(1.0, color="k", lw=0.8, ls="--")
                ax.set_ylim(0, y_hi)
                ax.set_title(f"{PRETTY[name]}\ngini={stats['gini']:.3f}, max/avg={stats['max_over_avg']:.2f}",
                             fontsize=8.5)
                ax.set_xlabel("drive id")
            for ax in axes[len(shown):]:
                ax.axis("off")
            for r in range(nrow):
                axes[r * ncol].set_ylabel("load share / fair share")
            fig.suptitle(f"{group_title}: per-drive access load, Zipf 1.0 (replica-split, seed 1) — "
                         "1.0 = equal share")
            fig.tight_layout()
            fig.savefig(out_dir / f"per_drive_load_zipf_{gname}.png")
            plt.close(fig)


def make_workload_distribution_plot(n_blocks, out_dir, seed=1):
    """workload_distributions.png: the five initial block-load distributions.

    Left : per-block access share (% of all accesses) vs popularity rank, log-log.
    Right: cumulative share of accesses vs the hottest fraction of blocks
           (uniform = diagonal; hotspot = straight kink through (20 %, 80 %)).
    """
    plt = _setup_mpl()
    palette = {
        "uniform": ("#7f7f7f", "-"),
        "zipf-0.7": ("#fdae6b", "-"),
        "zipf-1.0": ("#e6550d", "-"),
        "zipf-1.2": ("#a63603", "-"),
        "hotspot": ("#9467bd", "-"),
    }
    labels = {
        "uniform": "uniform",
        "zipf-0.7": "Zipf 0.7",
        "zipf-1.0": "Zipf 1.0",
        "zipf-1.2": "Zipf 1.2",
        "hotspot": "YCSB hotspot (20 % → 80 %)",
    }
    ranks = np.arange(1, n_blocks + 1, dtype=float)
    frac = ranks / n_blocks * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))
    for wname in WORKLOAD_NAMES:
        wl = generate_preset(wname, n_blocks, seed=seed)
        share = np.sort(wl.freqs)[::-1] * 100.0  # % of all accesses per block
        cum = np.cumsum(share)
        color, ls = palette[wname]
        ax1.loglog(ranks, share, color=color, ls=ls, lw=1.7, label=labels[wname])
        ax2.plot(frac, cum, color=color, ls=ls, lw=1.7)

    ax1.set_xlabel("block popularity rank  (1 = hottest)")
    ax1.set_ylabel("share of all accesses per block (%)")
    ax1.set_title("Per-block access share by popularity rank (log–log)")
    ax1.set_xlim(1, n_blocks)
    ax1.grid(True, which="major", alpha=0.3)
    ax1.legend(fontsize=8.5, loc="upper right", frameon=True, framealpha=0.92)

    ax2.plot([0, 100], [0, 100], color="black", lw=0.9, ls=":")
    ax2.text(60, 49, "diagonal = perfectly uniform", fontsize=8.5, rotation=0, color="#333333")
    ax2.plot([20, 20], [0, 80], color="#9467bd", lw=0.7, ls=":", alpha=0.7)
    ax2.plot([20], [80], "o", color="#9467bd", ms=5, zorder=5)
    ax2.annotate("hotspot: 20 % of blocks\ncarry 80 % of accesses", xy=(20, 80), xytext=(33, 55),
                 fontsize=8.5, color="#5e3c99",
                 arrowprops=dict(arrowstyle="->", color="#5e3c99", lw=0.9))
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 100)
    ax2.set_xlabel("hottest x % of blocks")
    ax2.set_ylabel("cumulative share of all accesses (%)")
    ax2.set_title("Concentration: cumulative access share vs blocks")
    ax2.grid(True, alpha=0.3)

    fig.suptitle(
        f"The five initial block-load distributions ({n_blocks:,} blocks, static access frequencies)\n"
        "left: each block's share of all accesses; right: cumulative share (a straight diagonal = uniform)",
        fontsize=12, y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out_dir / "workload_distributions.png")
    plt.close(fig)


def make_load_distribution_plot(dist_rows, out_dir, n_drives, n_seeds, algos, filename, title):
    """Per-drive load distributions (box + dot strip), split by algorithm group."""
    plt = _setup_mpl()
    vals: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in dist_rows:
        vals[(r["workload"], r["algorithm"])].append(float(r["load_over_fair"]))

    panel_titles = {
        "uniform": "uniform",
        "zipf-0.7": "Zipf 0.7",
        "zipf-1.0": "Zipf 1.0",
        "zipf-1.2": "Zipf 1.2",
        "hotspot": "YCSB hotspot (20/80)",
    }
    n_rows = len(algos)
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 2.6 + 1.08 * n_rows))
    axes = axes.ravel()
    rng = np.random.default_rng(0)
    ypos = np.arange(1, n_rows + 1)

    for ax in axes[len(WORKLOAD_NAMES):]:
        ax.axis("off")

    for pi, (ax, wname) in enumerate(zip(axes, WORKLOAD_NAMES)):
        data = [vals[(wname, n)] for n in algos]
        bp = ax.boxplot(
            data, vert=False, positions=ypos, widths=0.62, patch_artist=True,
            showfliers=False, whis=1.5,
            medianprops=dict(color="black", lw=1.3),
            whiskerprops=dict(color="#555555", lw=0.8),
            capprops=dict(color="#555555", lw=0.8),
            boxprops=dict(lw=0.7),
        )
        for patch, name in zip(bp["boxes"], algos):
            patch.set_facecolor(COLORS[name])
            patch.set_alpha(0.45)
            patch.set_edgecolor("black")
        for yi, d, name in zip(ypos, data, algos):
            jitter = rng.uniform(-0.24, 0.24, size=len(d))
            ax.scatter(d, yi + jitter, s=3.0, color=COLORS[name], alpha=0.20,
                       linewidths=0, zorder=1)
        ax.axvline(1.0, color="black", lw=1.0, ls="--", zorder=0)
        lo = min(0.6, min(min(d) for d in data))
        hi = max(1.25, max(max(d) for d in data) * 1.03)
        ax.set_xlim(lo, hi)
        ax.set_yticks(ypos)
        ax.set_ylim(n_rows + 0.6, 0.4)
        if pi % 3 == 0:
            ax.set_yticklabels([PRETTY[n] for n in algos], fontsize=8.5)
        else:
            ax.tick_params(labelleft=False)
        ax.set_title(panel_titles[wname], fontsize=10)
        ax.set_xlabel("per-drive load ÷ equal share  (1.0 = fair share)")
        ax.grid(False, axis="y")
        ax.grid(True, axis="x", alpha=0.3)

    n_values = n_drives * n_seeds
    fig.suptitle(
        f"{title}: per-drive access-load distributions (replica-split)\n"
        f"{n_drives} drives × {n_seeds} seeds = {n_values} loads per box; "
        "box = quartiles & median, whiskers = 1.5×IQR, dots = individual drive loads; "
        "dashed line = equal share 100/N % of all accesses",
        fontsize=12, y=0.985,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out_dir / filename)
    plt.close(fig)


def make_topology_plots(topo_rows, out_dir):
    plt = _setup_mpl()
    for gname, group_title, algos in PLOT_GROUPS:
        fig, axes = plt.subplots(1, 2, figsize=(max(9.5, 1.35 * len(algos) + 6.0), 4.3), sharey=True)
        x = np.arange(len(algos))
        for ax, change in zip(axes, ["add", "remove"]):
            vals = []
            ideal = None
            for name in algos:
                row = next(r for r in topo_rows if r["algorithm"] == name and r["change"] == change)
                vals.append(row["blocks_moved"])
                ideal = row["ideal_moved"]
            bars = ax.bar(x, vals, color=[COLORS[n] for n in algos], width=0.8)
            ax.axhline(ideal, color="k", ls="--", lw=1.0, label=f"drive-level ideal = {ideal:.3f}")
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", fontsize=7.5)
            ax.set_xticks(x)
            ax.set_xticklabels([PLOT_LABELS[n] for n in algos], fontsize=8, rotation=20, ha="right")
            verb = "adding" if change == "add" else "removing"
            ax.set_title(f"Blocks needing a replica change after {verb} one drive")
            ax.set_ylim(0, 1.05)
            ax.legend(fontsize=8, loc="upper left")
        axes[0].set_ylabel("fraction of blocks whose replica set changes")
        fig.suptitle(f"{group_title}: data movement when one drive is added / removed (Zipf 0.5, seed 1)",
                     fontsize=11.5, y=0.985)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(out_dir / f"topology_movement_{gname}.png")
        plt.close(fig)


def make_hetero_plots(rows_bytes, rows_load, out_dir):
    """Four figures: {uniform,frequency} x {bytes, load}, skew 0 top / skew 1 bottom."""
    plt = _setup_mpl()
    ref_style = dict(color="#d9d9d9", edgecolor="black", linewidth=0.5, hatch="///")
    skews = sorted({r["skew"] for r in rows_load})
    if len(skews) != 2:
        raise ValueError("expected exactly two skew values (0.0 and 1.0)")
    labels = {0.0: "Zipf skew 0 (uniform access)", 1.0: "Zipf skew 1.0"}
    classes = sorted({r["drive_tib"] for r in rows_bytes})
    ideal_grays = ["#f4f4f4", "#dcdcdc", "#c4c4c4", "#ababab", "#909090", "#757575"][: len(classes)]

    for gname, group_title, algos in PLOT_GROUPS:
        n_groups = 1 + len(algos)

        # ---------------- stored bytes per drive ----------------
        ymax_bytes = 0.0
        for r in rows_bytes:
            if r["algorithm"] in algos:
                ymax_bytes = max(ymax_bytes, r["bytes_gib_mean"] + r["bytes_gib_sd"],
                                 r["fair_gib_mean"] + r["fair_gib_sd"])
        minor = [str(k) for _ in range(n_groups) for k in classes]

        fig, axes = plt.subplots(2, 1, figsize=(max(11.5, 1.35 * n_groups + 5.8), 10.0), sharey=True)
        for ax, skew in zip(axes, skews):
            n_seeds = int(next(r["seeds"] for r in rows_bytes if r["skew"] == skew))
            ideal = [
                next(r["fair_gib_mean"] for r in rows_bytes
                     if r["skew"] == skew and r["algorithm"] == algos[0] and r["drive_tib"] == k)
                for k in classes
            ]
            actual = {
                n: [next(r["bytes_gib_mean"] for r in rows_bytes
                         if r["skew"] == skew and r["algorithm"] == n and r["drive_tib"] == k)
                    for k in classes]
                for n in algos
            }
            sds = {
                n: [next(r["bytes_gib_sd"] for r in rows_bytes
                         if r["skew"] == skew and r["algorithm"] == n and r["drive_tib"] == k)
                    for k in classes]
                for n in algos
            }
            _draw_grouped_bars(
                ax, algos, ideal, actual, sds, minor,
                "bars inside every group: drive capacity 1, 2, 3, 4 TiB (light → dark)",
                ymax_bytes, ideal_grays,
            )
            ax.set_ylabel("stored bytes per drive (GiB)")
            ax.set_title(f"{labels.get(skew, f'Zipf skew {skew:g}')} — mean ± sd over {n_seeds} seeds",
                         fontsize=10.5)

        handles = _group_legend_handles(
            algos, "ideal group: capacity-fair bytes (striped, one bar per 1/2/3/4 TiB class)"
        )
        fig.legend(handles=handles, ncol=5 if len(handles) <= 5 else 4, loc="upper center",
                   bbox_to_anchor=(0.5, 0.955), fontsize=8, frameon=False,
                   columnspacing=1.2, handlelength=1.6)
        fig.suptitle(
            f"Heterogeneous drives (1/2/3/4 TiB per host, equal host totals), {group_title}: stored bytes per drive\n"
            f"{n_groups} groups — ideal first, then one group per algorithm; every group has 4 bars "
            "(1, 2, 3, 4 TiB), mean ± sd over seeds",
            fontsize=12, y=0.992,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.885))
        fig.subplots_adjust(bottom=0.105)
        fig.savefig(out_dir / f"heterogeneous_{gname}_bytes.png")
        plt.close(fig)

        # ---------------- access load: equal share first, then algorithms ---------
        ymax_load = 0.0
        for r in rows_load:
            if r["algorithm"] in algos:
                ymax_load = max(ymax_load, r["busiest_drive_load_pct_mean"] + r["busiest_drive_load_pct_sd"],
                                r["equal_share_pct"])
        width = 0.74
        fig, axes = plt.subplots(2, 1, figsize=(max(11.5, 1.55 * n_groups + 6.5), 8.0), sharey=True)
        for ax, skew in zip(axes, skews):
            sub = {r["algorithm"]: r for r in rows_load if r["skew"] == skew}
            n_seeds = int(next(r["seeds"] for r in rows_load if r["skew"] == skew))
            x = np.arange(n_groups)
            eq = sub[algos[0]]["equal_share_pct"]
            ax.bar(x[0], eq, width, **ref_style)
            ax.text(x[0], eq + 0.06, f"{eq:.1f}", ha="center", va="bottom", fontsize=8.5)
            for j, name in enumerate(algos):
                r = sub[name]
                ax.bar(x[j + 1], r["busiest_drive_load_pct_mean"], width,
                       yerr=r["busiest_drive_load_pct_sd"], capsize=3,
                       color=COLORS[name], edgecolor="black", linewidth=0.4)
                ax.text(x[j + 1], r["busiest_drive_load_pct_mean"] + r["busiest_drive_load_pct_sd"] + 0.06,
                        f"{r['busiest_drive_load_pct_mean']:.1f}", ha="center", va="bottom", fontsize=8.5)
            ax.set_xticks(x)
            ax.set_xticklabels(["equal share\nper drive (striped)", *[PLOT_LABELS[n] for n in algos]],
                               fontsize=8.5)
            ax.set_ylim(0, ymax_load * 1.22)
            ax.set_ylabel("busiest drive's share of all accesses (%)")
            ax.set_title(f"{labels.get(skew, f'Zipf skew {skew:g}')} — mean ± sd over {n_seeds} seeds",
                         fontsize=10.5)
        fig.suptitle(
            f"Heterogeneous drives, {group_title}: access load of the busiest drive (replica-split, % of all accesses)\n"
            "striped equal per-drive share first, then every algorithm (mean ± sd)",
            fontsize=12, y=0.985,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(out_dir / f"heterogeneous_{gname}_load.png")
        plt.close(fig)


def make_dynamo_plots(rows, out_dir):
    """dynamo_strategies.png (primary + replica-split balance) and dynamo_strategies_cost.png."""
    plt = _setup_mpl()
    by = {(r["workload"], r["algorithm"], r["tokens_per_drive"]): r for r in rows}
    tokens = sorted({r["tokens_per_drive"] for r in rows})
    x = np.array(tokens, dtype=float)
    styles = {
        "consistent-ring": ("#1f77b4", "o", "Dynamo Strategy 1: classic ring (T vnodes / drive)"),
        "dynamo-balanced-ring": ("#8c564b", "s", "Dynamo Strategy 3: balanced ring (Q = N·T partitions)"),
    }

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    # (a) uniform access, primary-only imbalance: the quantity Strategy 3 fixes
    ax = axes[0]
    for name, (color, marker, label) in styles.items():
        y = np.array([by[("uniform", name, t)]["primary_load_max_over_avg_mean"] for t in tokens])
        e = np.array([by[("uniform", name, t)]["primary_load_max_over_avg_sd"] for t in tokens])
        ax.errorbar(x, y, yerr=e, color=color, marker=marker, ms=4, lw=1.6, capsize=2.5, label=label)
    ax.axhline(1.0, color="k", ls="--", lw=0.9)
    ax.axvline(256, color="0.45", ls=":", lw=1.0)
    ax.text(256 * 1.08, ax.get_ylim()[1] * 0.93 if ax.get_ylim()[1] > 0 else 3.2, "default\nT = 256",
            fontsize=7.5, color="0.3", va="top")
    ax.set_xscale("log", base=2)
    ax.set_xticks(x)
    ax.set_xticklabels([str(t) for t in tokens], fontsize=7.5, rotation=45)
    ax.set_xlabel("tokens / partitions per drive (= metadata entries per drive)")
    ax.set_ylabel("primary-only access load, max / avg")
    ax.set_title("uniform access: primary-replica imbalance\n(no token-arc variance for Strategy 3)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper right", frameon=True, framealpha=0.92)

    # (b) uniform access, replica-split busiest drive
    for ax, wname, title, ylabel in [
        (axes[1], "uniform", "uniform access: replica-split load\n(busiest drive, both strategies converge to the hash floor)",
         "busiest drive's share of all accesses (%)"),
        (axes[2], "zipf-1.0", "Zipf 1.0: replica-split load\n(hot-block lottery dominates; tokens buy little)",
         "busiest drive's share of all accesses (%)"),
    ]:
        for name, (color, marker, label) in styles.items():
            y = np.array([by[(wname, name, t)]["busiest_drive_load_pct_mean"] for t in tokens])
            e = np.array([by[(wname, name, t)]["busiest_drive_load_pct_sd"] for t in tokens])
            ax.errorbar(x, y, yerr=e, color=color, marker=marker, ms=4, lw=1.6, capsize=2.5, label=label)
        eq = 100.0 / 24.0
        ax.axhline(eq, color="k", ls="--", lw=0.9, label=f"equal share = {eq:.2f} %")
        ax.axvline(256, color="0.45", ls=":", lw=1.0)
        ax.set_xscale("log", base=2)
        ax.set_xticks(x)
        ax.set_xticklabels([str(t) for t in tokens], fontsize=7.5, rotation=45)
        ax.set_xlabel("tokens / partitions per drive (= metadata entries per drive)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_ylim(0, None)
        ax.grid(True, alpha=0.3)

    n_seeds = int(rows[0]["seeds"])
    fig.suptitle(
        "Dynamo: Strategy 1 (random tokens) vs Strategy 3 (equal partitions), swept at equal metadata\n"
        f"24 drives, R = 3, 50,000 blocks, mean ± sd over {n_seeds} seeds; dotted line = default T = 256 (6,144 entries)",
        fontsize=12, y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out_dir / "dynamo_strategies.png")
    plt.close(fig)

    # ---- cost: construction and per-placement time vs metadata size ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.9))
    for name, (color, marker, label) in styles.items():
        b = np.array([by[("uniform", name, t)]["build_time_s"] for t in tokens])
        p = np.array([by[("uniform", name, t)]["place_time_ms_mean"] for t in tokens])
        pe = np.array([by[("uniform", name, t)]["place_time_ms_sd"] for t in tokens])
        ax1.plot(x, b, color=color, marker=marker, ms=4, lw=1.6, label=label)
        ax2.errorbar(x, p, yerr=pe, color=color, marker=marker, ms=4, lw=1.6, capsize=2.5, label=label)
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(t) for t in tokens], fontsize=7.5, rotation=45)
    ax1.set_xlabel("tokens / partitions per drive")
    ax1.set_ylabel("algorithm construction time (s)")
    ax1.set_title("Building the placement structure\n(ring table vs Q-partition owner table)")
    ax1.grid(True, which="major", alpha=0.3)
    ax1.legend(fontsize=7.5, loc="upper left", frameon=True, framealpha=0.92)
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(t) for t in tokens], fontsize=7.5, rotation=45)
    ax2.set_xlabel("tokens / partitions per drive")
    ax2.set_ylabel("placement time for 50,000 blocks (ms)")
    ax2.set_title("Placing 50,000 blocks (both are O(log entries) lookups)")
    ax2.grid(True, alpha=0.3)
    fig.suptitle(
        "Dynamo token sweep: metadata table size vs build and lookup cost\n"
        f"single core Python, mean ± sd over {n_seeds} seeds (build time is deterministic)",
        fontsize=12, y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out_dir / "dynamo_strategies_cost.png")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cluster = make_cluster(args.drives, drives_per_host=args.drives_per_host, capacity=4 << 30)

    print(f"cluster: {cluster.n_drives} drives, {cluster.n_hosts} hosts, replication factor {args.replicas}, "
          f"{args.blocks} blocks")
    print("algorithms:", ", ".join(ALGO_ORDER))
    print("workloads :", ", ".join(WORKLOAD_NAMES))

    wl_seeds = range(args.seed, args.seed + args.workload_seeds)
    rows, profiles, dist_rows = workload_experiment(
        cluster, args.blocks, wl_seeds, out_dir, replicas=args.replicas
    )
    topo_rows = topology_run(cluster, args.blocks, args.seed, out_dir, replicas=args.replicas)
    hetero_seeds = range(args.seed, args.seed + args.hetero_seeds)
    hetero_bytes, hetero_load = heterogeneous_experiment(
        args.drives, args.drives_per_host, args.blocks, hetero_seeds, out_dir, replicas=args.replicas
    )
    dynamo_seeds = range(args.seed, args.seed + args.dynamo_seeds)
    dynamo_rows = dynamo_sweep_experiment(
        cluster, args.blocks, dynamo_seeds, out_dir, replicas=args.replicas
    )

    make_workload_plots(rows, profiles, out_dir, args.drives)
    make_load_distribution_plot(
        dist_rows, out_dir, args.drives, len(wl_seeds), UNIFORM_ALGORITHMS,
        "load_distributions_uniform.png", "Uniform-assuming algorithms",
    )
    make_load_distribution_plot(
        dist_rows, out_dir, args.drives, len(wl_seeds), FREQUENCY_ALGORITHMS,
        "load_distributions_frequency.png", "Frequency-aware algorithms",
    )
    make_workload_distribution_plot(args.blocks, out_dir, seed=args.seed)
    make_topology_plots(topo_rows, out_dir)
    make_hetero_plots(hetero_bytes, hetero_load, out_dir)
    make_dynamo_plots(dynamo_rows, out_dir)

    print("\nwrote:")
    for p in sorted(out_dir.iterdir()):
        print("  ", p)


if __name__ == "__main__":
    main()
