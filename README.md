# fs-hash — a block-placement emulator for distributed file systems

This project reimplements the best-known **block placement ("hashing") algorithms**
used by distributed storage systems, puts them behind one interface, and
simulates how well they spread blocks and *access load* across drives. The
algorithms are compared in three separate families:

* **uniform-assuming (load-oblivious) algorithms** — placement depends only on
  key, capacity weight and topology; access popularity is ignored. This group
  includes Dynamo Strategy 3's balanced ring, which also assumes uniform
  access;
* **Dynamo's ring strategies** — Strategy 1 (random vnodes) vs Strategy 3
  (equal partitions), swept over the number of vnodes / partitions; Strategy 1
  is shown only in this separate Dynamo story;
* **frequency-aware algorithms** — placement explicitly takes the access
  frequency of each block into account.

Algorithms included:

| family | name in code | what it models |
|---|---|---|
| load-oblivious | `modulo` | naive `hash(block) % N` (baseline; replicas = next drives) |
| load-oblivious | `rendezvous` | weighted rendezvous / HRW hashing with top-R on distinct hosts |
| load-oblivious | `statistical-rush` | RUSHT-style statistical hashing: normalised binary tree over hosts + weighted rendezvous for the drive |
| load-oblivious | `crush` | CRUSH-style hierarchy (root → host → drive) with straw2 buckets; what Ceph/RADOS uses underneath CephFS |
| uniform-assuming / Dynamo | `dynamo-balanced-ring` | Dynamo Strategy 3: Q equal-sized partitions, Q/S per drive, balanced token stealing on join/leave (charted with the uniform-assuming algorithms) |
| Dynamo (own story) | `consistent-ring` | consistent hashing with virtual nodes, host-aware replicas (Cassandra; Dynamo Strategy 1) |
| frequency-aware | `adaptive-rendezvous` | HRW whose drive weights are calibrated from observed replica-split load (40 damped iterations) |
| frequency-aware | `load-aware-rendezvous` | "power of m choices": HRW candidate lists + greedy least-loaded pick, hottest blocks first (m = 6) |
| frequency-aware | `bounded-load-ring` | Consistent Hashing with Bounded Loads (CHBL) on the classic ring: hot blocks are forwarded clockwise to the first drive within both an access-load and a byte budget (c = 1.02) |
| frequency-aware | `adaptive-crush` | CRUSH straw2 hierarchy with drive weights calibrated from access load ("reweight by load", 15 iterations) |
| frequency-aware | `hot-set-rendezvous` | HRW for the cold majority, least-loaded candidate pick for only the hottest 5 % of blocks |
| frequency-aware | `greedy-load` | centralised LPT greedy over all drives, hottest blocks first (oracle / upper-bound baseline) |

> Terminology note: CephFS itself is the POSIX layer; block placement is done by
> RADOS/CRUSH underneath. Cassandra hashes partition keys with Murmur3 onto a
> vnode ring. "Statistical hashing" here means the RUSH family (hash-driven
> pseudo-random draws, no ring), as opposed to ring-based consistent hashing.
> Dynamo's §6.2 "Strategy 3" (balanced partition ring) is modelled separately
> as `dynamo-balanced-ring`; Cassandra itself uses Strategy 1 (random vnodes).
> All "frequency-aware" methods need the block frequencies (an oracle in this
> emulator); `bounded-load-ring` is online in principle and only needs running
> per-drive load.

**References and theory checks:** `REFERENCES.md` lists the paper, original /
reference implementation, and any theoretical numbers for every algorithm
and workload model above, side by side with the measured values from this
emulator. `theory_check.py` reproduces the theoretical/Monte-Carlo numbers
(binomial floors, Dynamo's `Beta(T,(N-1)T)` token arcs, the
`max(1/N, f_max/R)` lower bound, movement ratios) from `results/*.csv`.

---

## Quick start

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/python -m pytest -q          # 126 tests
.venv/bin/python run_experiments.py    # ~6-8 min; writes results/
.venv/bin/python run_experiments.py --quick   # smaller smoke run (~1 min, 20k blocks, 2/3/2 seeds)
```

`--workload-seeds N`, `--hetero-seeds N` and `--dynamo-seeds N` change how
many seeds the workload comparison (default 8), the heterogeneous-drive
experiment (default 10) and the Dynamo token sweep (default 8) average.

Requires Python ≥ 3.10, `numpy`, `matplotlib` (plots), `pytest` (tests).

## Model

```
Cluster  : drives with {id, capacity, weight, host, rack}; weight defaults to capacity
Workload : blocks with {key (uint64), size (bytes), freq (access share, sums to 1)}
Algorithm: place(keys, replicas) -> drive ids, shape (n_blocks, replicas)
```

### Workloads (`fshash/workload.py`)

`generate_preset(name, n, seed=...)` builds one of five named workloads used by
the comparison experiment; `generate_workload(..., model=...)` exposes the three
underlying frequency models:

* **`uniform`** — every block equally likely.
* **`zipf`** — access share of the block with popularity rank `r` is
  proportional to `r^-s`; ranks are scattered over random blocks (the analogue
  of YCSB's ScrambledZipfianGenerator). Used with skew 0.7, 1.0 and 1.2.
* **`hotspot`** — YCSB's HotspotIntegerGenerator with its defaults: 20 % of
  blocks form a hot set that receives 80 % of all accesses (uniform inside the
  hot set and inside the cold set). A flat-headed skew: 10,000 warm blocks,
  hottest block only 0.01 %.

What the five presets mean for 50,000 blocks:

| workload | hottest block | top 100 | top 1 % (500) | top 10 % | top 20 % |
|---|---|---|---|---|---|
| uniform | 0.002 % | 0.2 % | 1.0 % | 10.0 % | 20.0 % |
| zipf-0.7 | 1.21 % | 12.7 % | 22.6 % | 48.4 % | 60.4 % |
| zipf-1.0 | 8.77 % | 45.5 % | 59.6 % | 79.8 % | 85.9 % |
| zipf-1.2 | 19.93 % | 71.8 % | 82.7 % | 93.3 % | 95.7 % |
| hotspot | 0.01 % | 0.8 % | 4.0 % | 40.0 % | 80.0 % |

The five distributions themselves are drawn in
`results/workload_distributions.png`: left, each block's access share vs its
popularity rank (log–log); right, cumulative access share vs the hottest
fraction of blocks (uniform = diagonal, hotspot's 20 % → 80 % kink, Zipf 1.2
reaching 82.7 % at the top 1 %).

Notes: YCSB's own `zipfian` distribution is θ = 0.99, which at ~100k records
has almost exactly the concentration of our `zipf-1.0` at 50k (hottest 7.8 %
vs 8.8 %, top 1 % 60.5 % vs 59.6 %). All five models are i.i.d. and static:
no drifting hot set, no bursts, no scans, no correlation between blocks of the
same file.

Every placement is deterministic (SplitMix64 mixing of key and salt), so any
node can compute it from the cluster snapshot alone. Placement results refer
to drives by **id**, never by list position, so topology changes cannot
silently change the meaning of an old mapping.

### Metrics (`fshash/metrics.py`)

* **load (replica-split)** — each block's access share is divided equally
  between its R replicas (models reads served by any replica). Reported as
  Gini, `max/avg` and per-drive bars. This is the primary load metric.
* **owner load** — accesses charged to the primary replica only (column 0).
* **capacity** — bytes stored per drive summed over all replicas, compared to
  the capacity-proportional ideal (`weight / sum(weights)`, with weight
  defaulting to capacity). With uniform drives this equals the equal-share
  ideal; with heterogeneous drives it measures whether bigger drives hold
  proportionally more bytes.
* **movement(old, new)** — after adding/removing one drive:
  * `blocks_moved`: fraction of blocks whose *set* of replica drives changed
    (these blocks need a copy created/deleted);
  * `bytes_moved`: the same weighted by block size;
  * `replicas_moved`: fraction of (block, replica slot) pairs that changed
    drive — larger than `blocks_moved / R` when slots shuffle;
  * reference: drive-level ideal `R/(N+1)` for adding and `R/N` for removing a
    drive (each of the R replica layers should put `1/(N+1)` of its keys on
    the new drive).

## Algorithms in detail

### Load-oblivious (uniform-assuming) family

These are the classic distributed placement functions. They treat every block
as equally likely, so any imbalance under skew is pure bad luck of which drive
caught the hottest blocks. Dynamo's Strategy 3 balanced ring (described in the
Dynamo section below) also assumes uniform access and is charted with this
group; Strategy 1 (`consistent-ring`) is charted only in the Dynamo story.

**Modulo** (`algorithms/modulo.py`). Perfectly uniform, remaps ~everything on
resize: only a baseline.

**Rendezvous / HRW** (`algorithms/hrw.py`). For each drive
`score_d = ln(u(key, d)) / weight_d` and the top-R drives on distinct hosts
win (an exponential race with rate `weight_d`). `O(N)` hashes per lookup, no
state besides the drive list.

**Statistical / RUSHT** (`algorithms/statistical.py`). Hosts are sub-clusters
in a balanced binary tree with node weights = sum of host weights. Descending
the tree compares `u(key, replica, node_id, attempt)` with
`W_left / (W_left + W_right)` — a ratio normalised per node, which is what
gives RUSH its minimal-movement property. Inside the chosen host a drive is
picked by weighted rendezvous. Host collisions for replicas increment
`attempt` and redraw.

*Deviations from the paper:* sub-clusters = hosts (RUSH is defined for
sub-clusters of disks); the paper's prime-modulus arithmetic inside a
sub-cluster is replaced by rendezvous because prime arithmetic reshuffles
about half of a host's blocks when a drive is added; retries enforce distinct
hosts, which RUSHT itself does not (the paper lists that as a drawback). The
tree is rebuilt when the set of hosts changes, so adding a *new host* moves
extra data; adding a drive to an existing host (the common case, and what the
emulator does) keeps all node ids stable.

**CRUSH** (`algorithms/crush.py`). A two-level hierarchy (root → hosts →
drives) with a straw bucket at each level. We use **straw2** scores
(`ln(u)/weight`), as modern Ceph does: the original straw score
(`u * weight`) is severely biased — raising one host's weight by 25% makes it
win ~84 % of the time instead of 20 %, which we measured as ~20 % of all
blocks moving for one added drive before switching to straw2. Host collisions
increment the retry counter and redraw the whole path (CRUSH's `r` counter),
so replica slots can cascade.

### Dynamo: Strategy 1 vs Strategy 3

**Consistent ring** (`algorithms/ring.py`, Dynamo Strategy 1 / Cassandra).
Ring positions are `mix64(seed(drive_id, vnode_number))`, so points depend
only on drive ids. Each drive gets `vnodes_per_drive` virtual nodes per
average-weight drive (default 256, Cassandra's `num_tokens`), scaled by
weight. Replicas are the next distinct hosts clockwise
(NetworkTopologyStrategy). Because token positions are random, the arc a
drive owns is random: uniform-load balance noise scales as `1/sqrt(vnodes)`,
so with 256 vnodes/drive the primary share is off by ~14 % in `max/avg` and
the replica-split `max/avg` is ~1.05 regardless of how many blocks exist —
this is exactly the problem Dynamo §6.2 addresses.

**Dynamo balanced ring** (`algorithms/balanced_ring.py`, Dynamo Strategy 3).
The hash space is cut into a fixed number Q of equal partitions (default
**6144 = 256 partitions per drive on the 24-drive cluster**, deliberately the
same number of token/owner entries per node as the classic ring's 256 vnodes
per drive, so the two are compared at equal metadata as in Dynamo's
Figure 8). A block's primary is the owner of its partition, and every drive
owns ~Q/S partitions — so primary load has no token-variance term, only the
hash-sampling floor. Owner accounts are reconstructed by replaying joins in
ascending drive id order: the first drive owns everything, and each later
drive draws its target number of pseudo-random token positions and steals
partitions from owners that currently hold more than their own target. This
is the emulator's stateless stand-in for Dynamo's coordinated token stealing:
adding a drive with the next id replays as a real join (the new drive takes
only its fair share, primary movement = ideal 1/(N+1)); `shrunk_cluster` now
removes the largest-id drive (the most recently joined) so removal replays as
a real leave (movement = ideal 1/N). Removing an *older* drive would reshape
the replayed history and move more than a stateful Dynamo would, because a
snapshot cannot know the history. Partitions are fixed independently of S —
if Q depended on the drive count, every key would change partition on any
resize. Replicas use the same clockwise, host-distinct preference walk as the
classic ring; that walk gives replica-split load its own noise floor of about
`1/sqrt(Q/S)` per slot, which is why at very small Q/S the balanced ring is
not better than the classic ring on replica-split load even though its
primary layer is already balanced. Dynamo's Strategy 2 (equal partitions +
random-token placement, decoupled partitioning) is not implemented: its
advantages are operational (archival, range scans, bootstrapping) and at
equal metadata it has the worst balance of the three.

Both strategies are swept in the Dynamo section of the results
(`partitions = 24 × T` for Strategy 3, `vnodes_per_drive = T` for Strategy 1,
so both have T token/owner entries per drive at every point). Strategy 3 fixes
the random-arc variance, not popularity skew: at Zipf 1.0 both rings are
dominated by which drives happen to receive the hottest blocks.

### Frequency-aware family

All six take the access-frequency vector into account. They sit at different
points of the balance / byte-drift / migration trade-off.

**Frequency-adaptive HRW** (`FrequencyAdaptiveRendezvous`). Keeps the HRW
function, but calibrates effective weights from the observed replica-split
load for 40 damped iterations (decay 0.95):
`log w_eff += step * (log target_share - log load_share)`, clipped to
`base_weight * [1/2.5, 2.5]`. It is an oracle/periodic-rebalancing method:
`fit(workload, replicas)` needs the block population and its frequencies. Its
update is discrete (a hot block changes owner at weight thresholds), so
improvement saturates and it cannot fix a single hot block whose load exceeds
a drive's fair share.

**Load-aware rendezvous** (`LoadAwareRendezvous`, the power-of-m baseline).
Every block gets its deterministic HRW ranking; take the top `candidates`
distinct-host drives as its candidate set (default 6). A coordinator processes
blocks hottest-first and assigns replica slot 1 to the least-loaded candidate,
slot 2 to the least-loaded remaining candidate, etc., charging `freq/R` to
each chosen drive. This is the "power of m choices" idea specialised to
replicated blocks. It is deterministic given the population, needs one
rebalancing pass, and falls back to plain HRW for populations it was not
fitted on. It reaches the workload's theoretical load lower bound on
all five workloads, but the price is migration: the greedy optimum differs from HRW
for most blocks (hot and cold), so it moves far more data than plain HRW.

**Bounded-load ring** (`BoundedLoadRing`, after Mirrokni, Thorup &
Zadimoghaddam, "Consistent Hashing with Bounded Loads", SODA 2018,
arXiv:1608.01350). Keeps the classic ring and gives every drive a capacity
`c × fair share` (`load_factor = 1.02` by default); a block tries its home
drive and, if that drive is full, is forwarded clockwise to the first eligible
drive that still has room (the paper's linear-probing forwarding). Blocks are
inserted hottest-first. Two storage-specific adaptations: (1) the budget is
enforced on **both** access load and stored bytes (`c × capacity-fair bytes`),
because a pure access-load cap otherwise dumps thousands of cold blocks on
drives that happen to have access slack; (2) if no eligible drive fits both
budgets (unavoidable when one hot block's `freq/R` exceeds the cap, e.g.
Zipf 1.2), the drive with the smallest relative overfill is used, so the caps
are soft bounds. It falls back to the classic ring for key sets it was not
fitted on. In the paper the algorithm is online and needs no frequency
vector; here `fit()` uses the frequencies only to order blocks hottest-first.

**Adaptive CRUSH** (`AdaptiveCrush`). The same feedback idea as
frequency-adaptive HRW, applied to CRUSH's straw2 hierarchy: keep the
root → host → drive structure and salts, calibrate drive weights from the
observed access load for 15 damped iterations (gain 0.5, decay 0.95,
`w_eff` clipped to `base_weight × [1/2.5, 2.5]`). Ceph already has a
drive-level loop of this kind ("reweight by utilization") for stored bytes;
this is its access-load analogue. It is not identical to adaptive HRW
because changing a drive weight also changes its host's weight (CRUSH chooses
the host first) and host-collision retries couple slots.

**Hot-set rendezvous** (`HotSetRendezvous`). The full load-aware variant
re-places every block; the overlay re-places only the hottest
`hot_fraction = 5 %` of blocks. Cold blocks keep their plain HRW placement
and their load is accumulated first; then the hot blocks, hottest first, give
each replica to the least-loaded drive among their top-6 HRW candidates on
distinct hosts. `hot_fraction = 1` is exactly `load-aware-rendezvous`, and
`0` is plain HRW. The idea is hot-key promotion / partial reconfiguration
(compare D-HASH's hot-key promotion and PopRing's popularity-aware replica
placement): most of the imbalance comes from a small popular subset, so a
small, popularity-ranked override recovers most of the balance while keeping
the cold tail's locality and stability. The overlay needs the popularity
ranking (an oracle here, in practice estimated from access counts) and falls
back to plain HRW for key sets it was not fitted on.

**Greedy LPT** (`GreedyLoad`). Longest-Processing-Time-first scheduling for
replicated blocks: sort blocks hottest-first and give each replica to the
currently least-loaded eligible drive on an unused host. It is the
centralised limit of the power-of-m family (all drives are candidates, every
block is placed greedily) and needs global frequency knowledge and a single
coordinator, so it is an oracle / upper-bound baseline rather than a
distributed placement function. It falls back to HRW for unfitted key sets.
Like the other frequency-aware algorithms it targets equal access load per
drive and ignores capacity weights.

## Results (default run: 24 drives, 6 hosts × 4, R=3, 50,000 blocks)

See `results/run.log` for the full console tables and `results/*.csv` for the
raw numbers. Regenerate with `run_experiments.py`. `REFERENCES.md` maps the
measured numbers to the published theory (binomial random-assignment floors,
Dynamo token-arc model, CHBL cap, power-of-choices / LPT bounds, movement
lower bounds).

### Access load across workloads (busiest drive, % of all accesses, mean ± sd over 8 seeds)

Every cell is the busiest drive's replica-split share of all accesses (the
equal per-drive share is `100/24 = 4.17 %`), averaged over 8 seeds (seeds 1–8,
50,000 blocks, 24 drives, R = 3). Lower is better. At Zipf 1.2 the hottest
block alone is 19.93 % of accesses, so its three replicas each receive
6.64 % — a hard lower bound for any R = 3 placement.

**Uniform-assuming algorithms** (modulo, rendezvous, RUSH-T, CRUSH and Dynamo Strategy 3 balanced ring):

| algorithm | uniform | Zipf 0.7 | Zipf 1.0 | Zipf 1.2 | hotspot 20/80 |
|---|---|---|---|---|---|
| modulo | 4.28 ± 0.03 | 4.70 ± 0.16 | 7.49 ± 0.86 | 11.35 ± 1.59 | 4.36 ± 0.09 |
| rendezvous | 4.27 ± 0.02 | 4.65 ± 0.11 | 6.97 ± 0.52 | 10.29 ± 0.98 | 4.31 ± 0.03 |
| statistical-rush | 4.27 ± 0.03 | 4.76 ± 0.19 | 7.52 ± 1.06 | 11.34 ± 1.95 | 4.37 ± 0.05 |
| crush | 4.25 ± 0.03 | 4.67 ± 0.09 | 7.10 ± 0.49 | 10.65 ± 1.06 | 4.34 ± 0.03 |
| dynamo-balanced-ring | 4.38 ± 0.03 | 4.64 ± 0.14 | 6.96 ± 0.67 | 10.22 ± 1.09 | 4.44 ± 0.05 |

**Frequency-aware algorithms:**

| algorithm | uniform | Zipf 0.7 | Zipf 1.0 | Zipf 1.2 | hotspot 20/80 |
|---|---|---|---|---|---|
| adaptive-rendezvous | 4.17 ± 0.00 | 4.24 ± 0.08 | 5.77 ± 0.36 | 9.03 ± 0.60 | 4.17 ± 0.00 |
| load-aware-rendezvous | 4.17 ± 0.00 | 4.17 ± 0.00 | 4.17 ± 0.00 | 6.64 ± 0.00 | 4.17 ± 0.00 |
| bounded-load-ring | 4.25 ± 0.00 | 4.34 ± 0.03 | 4.57 ± 0.01 | 6.64 ± 0.00 | 4.28 ± 0.01 |
| adaptive-crush | 4.17 ± 0.00 | 4.20 ± 0.04 | 6.16 ± 0.61 | 9.46 ± 0.93 | 4.17 ± 0.00 |
| hot-set-rendezvous | 4.17 ± 0.00 | 4.17 ± 0.00 | 4.17 ± 0.00 | 7.03 ± 0.00 | 4.17 ± 0.00 |
| greedy-load | 4.17 ± 0.00 | 4.17 ± 0.00 | 4.17 ± 0.00 | 6.64 ± 0.00 | 4.17 ± 0.00 |

**Dynamo Strategy 1 ring** (shown only in the Dynamo story; Strategy 3 is in the uniform-assuming table above):

| algorithm | uniform | Zipf 0.7 | Zipf 1.0 | Zipf 1.2 | hotspot 20/80 |
|---|---|---|---|---|---|
| consistent-ring | 4.47 ± 0.03 | 4.78 ± 0.15 | 7.55 ± 0.75 | 11.44 ± 1.32 | 4.51 ± 0.05 |

Stored bytes on the most-overfilled drive (GiB; fair share 24.41 GiB per
drive, mean ± sd over 8 seeds). Bytes do not depend on the access workload
for the load-oblivious and Dynamo algorithms, so those rows are constant:

**Uniform-assuming algorithms** (modulo, rendezvous, RUSH-T, CRUSH and balanced ring):

| algorithm | uniform | Zipf 0.7 | Zipf 1.0 | Zipf 1.2 | hotspot 20/80 |
|---|---|---|---|---|---|
| modulo | 25.1 ± 0.2 | 25.1 ± 0.2 | 25.1 ± 0.2 | 25.1 ± 0.2 | 25.1 ± 0.2 |
| rendezvous | 25.0 ± 0.1 | 25.0 ± 0.1 | 25.0 ± 0.1 | 25.0 ± 0.1 | 25.0 ± 0.1 |
| statistical-rush | 25.0 ± 0.2 | 25.0 ± 0.2 | 25.0 ± 0.2 | 25.0 ± 0.2 | 25.0 ± 0.2 |
| crush | 24.9 ± 0.2 | 24.9 ± 0.2 | 24.9 ± 0.2 | 24.9 ± 0.2 | 24.9 ± 0.2 |
| dynamo-balanced-ring | 25.7 ± 0.2 | 25.7 ± 0.2 | 25.7 ± 0.2 | 25.7 ± 0.2 | 25.7 ± 0.2 |

**Frequency-aware algorithms:**

| algorithm | uniform | Zipf 0.7 | Zipf 1.0 | Zipf 1.2 | hotspot 20/80 |
|---|---|---|---|---|---|
| adaptive-rendezvous | 24.4 ± 0.0 | 26.4 ± 0.2 | 34.4 ± 2.3 | 34.7 ± 2.0 | 25.3 ± 0.2 |
| load-aware-rendezvous | 24.4 ± 0.0 | 24.4 ± 0.0 | 24.7 ± 0.1 | 42.2 ± 8.6 | 24.5 ± 0.0 |
| bounded-load-ring | 24.9 ± 0.0 | 25.5 ± 0.2 | 26.8 ± 0.1 | 27.9 ± 0.0 | 25.1 ± 0.1 |
| adaptive-crush | 24.4 ± 0.0 | 26.7 ± 0.4 | 34.4 ± 1.9 | 35.0 ± 2.3 | 25.3 ± 0.2 |
| hot-set-rendezvous | 24.4 ± 0.0 | 25.0 ± 0.1 | 25.2 ± 0.2 | 25.9 ± 0.3 | 24.9 ± 0.1 |
| greedy-load | 24.4 ± 0.0 | 24.4 ± 0.0 | 24.5 ± 0.0 | 27.9 ± 0.0 | 24.4 ± 0.0 |

**Dynamo Strategy 1 ring** (shown only in the Dynamo story; Strategy 3 is above):

| algorithm | uniform | Zipf 0.7 | Zipf 1.0 | Zipf 1.2 | hotspot 20/80 |
|---|---|---|---|---|---|
| consistent-ring | 26.2 ± 0.2 | 26.2 ± 0.2 | 26.2 ± 0.2 | 26.2 ± 0.2 | 26.2 ± 0.2 |

Load Gini (from `static_balance.csv`): the non-ring uniform-assuming
algorithms are 0.0059–0.0072 at uniform, 0.15–0.16 at Zipf 1.0 and 0.30–0.32
at Zipf 1.2; the Dynamo rings are higher at uniform/hotspot
(Strategy 1: 0.0248/0.0264; Strategy 3: 0.0146/0.0164). The frequency-aware
variants:

| algorithm | uniform | Zipf 0.7 | Zipf 1.0 | Zipf 1.2 | hotspot |
|---|---|---|---|---|---|
| adaptive-rendezvous | 0.0000 | 0.0019 | 0.0609 | 0.2123 | 0.0002 |
| load-aware-rendezvous | 0.0001 | 0.0000 | 0.0000 | 0.0757 | 0.0000 |
| bounded-load-ring | 0.0146 | 0.0241 | 0.0594 | 0.1402 | 0.0156 |
| adaptive-crush | 0.0001 | 0.0013 | 0.0824 | 0.2302 | 0.0003 |
| hot-set-rendezvous | 0.0001 | 0.0001 | 0.0001 | 0.0906 | 0.0002 |
| greedy-load | 0.0000 | 0.0000 | 0.0000 | 0.0743 | 0.0000 |

What the tables say:

* **Uniform-assuming algorithms cannot see the skew.** The non-ring ones sit
  at 4.25–4.28 % on uniform and 4.31–4.37 % on hotspot, then 4.65–4.76 %
  (Zipf 0.7), 6.97–7.52 % (Zipf 1.0) and 10.3–11.4 % (Zipf 1.2); the
  balanced ring sits at 4.38 / 4.44 / 4.64 / 6.96 / 10.2 % on the same rows.
  At Zipf ≥ 1 the seed-to-seed sd (0.5–2.0 points)
  is as large as the gaps between them, so they are not meaningfully ranked
  against each other under strong skew.
* **Frequency-aware reweighting (adaptive HRW) helps but saturates.**
  5.77 % at Zipf 1.0 (vs 7.0–7.6 for load-oblivious) and 9.03 % at Zipf 1.2
  (vs 10.3–11.4) — while drifting to 34.4–34.7 GiB on the worst drive at
  Zipf 1.0–1.2. Its CRUSH sibling `adaptive-crush` improves
  CRUSH too (7.10 → 6.16 % at Zipf 1.0, Gini 0.157 → 0.082) but is less
  effective than adaptive HRW (host coupling and retry cascades) and has
  similar byte drift (34.4–35.0 GiB).
* **Power-of-m selection reaches the lower bound.** `load-aware-rendezvous`
  and `greedy-load` both hit 4.17 % everywhere up to Zipf 1.0 and the hard
  bound 6.64 % at Zipf 1.2; `greedy-load` also gets 0.000 Gini because it
  controls the whole placement, while load-aware chooses among only 6
  candidates. But load-aware's worst drive at Zipf 1.2 is 42.2 ± 8.6 GiB
  (cold blocks stacked on access-light drives), whereas greedy distributes
  cold blocks evenly and stays at 27.9 GiB. Both move far more data on
  resize than plain HRW (see the topology table).
* **The hot-set overlay gets almost all of the benefit for 5 % of the
  blocks.** `hot-set-rendezvous` matches the 4.17 % lower bound on uniform,
  hotspot, Zipf 0.7 and Zipf 1.0, reaches 7.03 % at Zipf 1.2 (vs
  6.64 bound, 10.2–11.4 classic) and keeps stored bytes at 24.4–25.9 GiB on
  every workload — close to plain HRW. Only blocks in the hottest 5 % can
  move relative to HRW.
* **The bounded-load ring is the best "online-style" balance with bounded
  byte drift.** At c = 1.02 it gives 4.25 / 4.34 / 4.57 / 6.64 / 4.28 %
  across the five workloads, with worst-drive bytes 24.9–27.9 GiB
  (never more than 1.15× fair). Its uniform-load Gini (0.0146) equals the
  balanced ring's; its cap guarantees a ceiling (4.25 % vs 4.38 % busiest)
  rather than equalising further. Under skew its Gini (0.059 at Zipf 1.0,
  0.140 at Zipf 1.2) is better than adaptive HRW (0.061 and 0.212). It needs
  the frequencies only to insert hottest-first and is the only method here
  whose cap is a direct, per-drive bound.

Charts (grouped bars: **striped ideal group first**, then one group per
algorithm; bars inside a group = workloads light → dark, mean ± sd over 8
seeds):

* `results/uniform_load.png`, `results/uniform_bytes.png` — the five
  uniform-assuming algorithms: modulo, rendezvous, RUSH-T, CRUSH and the
  Dynamo Strategy 3 balanced ring (6 groups, 5 bars per group; Strategy 1's
  consistent ring is not here, it lives in the Dynamo story). Ideal = equal
  share 4.17 % / fair bytes 24.41 GiB.
* `results/frequency_load.png`, `results/frequency_bytes.png` — the six
  frequency-aware algorithms (7 groups, 5 bars per group).
* `results/load_distributions_uniform.png`,
  `results/load_distributions_frequency.png` — the whole per-drive load
  distribution per group: one panel per workload, one box + dot strip per
  algorithm, pooling every drive in every seed (24 drives × 8 seeds = 192
  loads per box), normalised so 1.0 = equal share. Shows spread, outliers and
  bimodality (e.g. load-aware HRW at Zipf 1.2) that the busiest-drive summary
  hides. Raw values: `results/load_distributions.csv`.
* `results/per_drive_load_zipf_uniform.png`,
  `results/per_drive_load_zipf_frequency.png` — per-drive load profile at
  Zipf 1.0 (seed 1), the detail behind the busiest-drive number.
* `results/workload_distributions.png` — the five initial block-load
  distributions (see Workloads above).

Runtime for 50,000 blocks, 24 drives (Python, single core): modulo ~0.001 s,
ring ~0.01 s total (0.0006 s build + 0.006 s placement), balanced ring
~0.02 s total (0.010 s owner-table build + 0.006 s placement), rendezvous
0.03–0.06 s, RUSH-T and CRUSH ~0.12–0.24 s, load-aware 0.3–0.5 s, adaptive
HRW ~1.5 s (40 full placement passes), adaptive CRUSH ~1.9 s (15 passes),
bounded-load ring 0.2–1.1 s (depending on skew), hot-set ~0.05 s, greedy
~0.5 s.

### Dynamo: Strategy 1 vs Strategy 3, swept over vnodes / partitions

`dynamo_tokens.csv` holds the full sweep: T = 1, 2, 4, …, 4096 tokens per
drive for Strategy 1 (`vnodes_per_drive = T`) and Q = 24 × T equal partitions
for Strategy 3, i.e. **the same number of metadata entries per drive at every
point**. Uniform and Zipf 1.0 workloads, 8 seeds, 50,000 blocks. This is the
equal-metadata comparison of Dynamo's §6.2 / Figure 8.

Uniform access, selected T (mean ± sd over 8 seeds; entries = N·T total):

| T per drive | entries | S1 primary m/a | S3 primary m/a | S1 busiest % | S3 busiest % | S1 Gini | S3 Gini | S1 worst GiB | S3 worst GiB | S1 build | S3 build |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 24 | 3.286 ± 0.052 | 1.037 ± 0.009 | 7.81 ± 0.07 | 5.62 ± 0.04 | 0.2666 | 0.1639 | 45.74 | 32.95 | 0.36 ms | 0.73 ms |
| 4 | 96 | 1.829 ± 0.024 | 1.046 ± 0.013 | 8.08 ± 0.03 | 6.99 ± 0.04 | 0.1829 | 0.2093 | 47.31 | 40.93 | 0.35 ms | 0.94 ms |
| 16 | 384 | 1.553 ± 0.037 | 1.046 ± 0.006 | 5.92 ± 0.07 | 5.38 ± 0.03 | 0.1070 | 0.0752 | 34.71 | 31.52 | 0.35 ms | 1.43 ms |
| 64 | 1,536 | 1.242 ± 0.024 | 1.042 ± 0.010 | 4.91 ± 0.06 | 4.71 ± 0.03 | 0.0499 | 0.0364 | 28.78 | 27.62 | 0.40 ms | 2.88 ms |
| **256** | **6,144** | **1.138 ± 0.018** | **1.042 ± 0.012** | **4.47 ± 0.03** | **4.38 ± 0.03** | **0.0248** | **0.0146** | **26.19** | **25.68** | **0.64 ms** | **9.84 ms** |
| 1,024 | 24,576 | 1.071 ± 0.016 | 1.039 ± 0.008 | 4.38 ± 0.04 | 4.37 ± 0.02 | 0.0144 | 0.0116 | 25.67 | 25.62 | 1.66 ms | 34.60 ms |
| 4,096 | 98,304 | 1.054 ± 0.014 | 1.046 ± 0.009 | 4.32 ± 0.03 | 4.28 ± 0.03 | 0.0082 | 0.0076 | 25.29 | 25.06 | 6.65 ms | 127.93 ms |

(For reference, `place_time` is 4.5–7.5 ms per 50,000 blocks for both
strategies across the whole sweep; construction time above is per algorithm
instance. T = 256 is the bold "equal-metadata default" row.)

Zipf 1.0, selected T (mean over 8 seeds; the sd of busiest % is 0.2–1.6
percentage points and grows with T for S3):

| T per drive | S1 primary m/a | S3 primary m/a | S1 busiest % | S3 busiest % | S1 Gini | S3 Gini |
|---|---|---|---|---|---|---|
| 1 | 3.888 | 2.938 | 9.36 ± 1.19 | 8.25 ± 0.90 | 0.3049 | 0.2369 |
| 4 | 3.152 | 2.988 | 8.91 ± 1.64 | 9.06 ± 1.31 | 0.2354 | 0.2497 |
| 16 | 2.955 | 2.939 | 7.96 ± 0.49 | 7.80 ± 1.07 | 0.1895 | 0.1698 |
| 64 | 3.119 | 3.095 | 7.54 ± 0.85 | 7.04 ± 0.56 | 0.1642 | 0.1588 |
| 256 | 3.018 | 2.914 | 7.55 ± 0.75 | 6.96 ± 0.67 | 0.1612 | 0.1449 |
| 1,024 | 3.015 | 3.133 | 7.66 ± 0.94 | 7.41 ± 0.59 | 0.1581 | 0.1584 |
| 4,096 | 3.023 | 2.986 | 7.57 ± 0.55 | 7.27 ± 1.17 | 0.1533 | 0.1502 |

What the sweep shows:

1. **Strategy 3 removes the primary token-arc variance completely.** Its
   primary-only max/avg is 1.04–1.05 at every T (the block-hash sampling
   floor: each drive owns exactly 1/N of the hash space). Strategy 1 falls
   from 3.29 at T = 1 to 1.83 at T = 4, 1.24 at T = 64, 1.14 at T = 256 and
   1.05 at T = 4096 — the textbook `1/sqrt(T)` arc noise, reaching Strategy 3's
   floor only with ~16× more entries than the default.
2. **On replica-split load, Strategy 3's edge is modest but real — once T is
   not tiny.** At the equal-metadata default T = 256, S3 is 4.38 % vs 4.47 %
   for S1 (Gini 0.0146 vs 0.0248; worst drive 25.68 vs 26.19 GiB). S3 at 256
   entries per drive already matches S1 at 1,024 entries (both 4.38 %, Gini
   0.0146 vs 0.0144) — about **4× fewer entries for the same replica-split
   balance** at this scale. At T = 1–4 the picture is noisy and S3 is not
   better (5.62–6.99 % vs 6.60–8.08 %) because the replica-slot walk's
   `1/sqrt(Q/S)` noise, not primary ownership, dominates replica-split load;
   from T = 8 on S3 is ahead at every T.
3. **Tiny T hurts stored bytes for both rings.** At T = 1–4 the worst drive
   reaches 45.7–47.3 GiB for S1 and 33.0–40.9 GiB for S3 (fair 24.41 GiB)
   because a handful of tokens plus host-aware replica skipping leaves some
   drives with far more replica slots. From T = 256 both are at 25.7–26.2 GiB.
4. **Under Zipf 1.0, tokens buy nothing for either strategy.** Busiest drive
   stays 7.0–9.4 % across the whole sweep and primary max/avg stays ~2.9–3.9:
   which drives catch the hottest blocks dominates both rings. The primary
   layer of S3 is also swamped (2.91–2.99 at T = 64–4096) because the hot
   blocks themselves are lumpy. Dynamo §6.2 is about the near-uniform regime,
   and that is exactly where the sweep shows its effect.
5. **Metadata cost.** At 98,304 entries S3's owner-table build is 128 ms vs
   6.6 ms for S1's ring (≈19×; at the 6,144-entry default 9.8 ms vs 0.64 ms,
   ≈15×) in this Python emulator, and both scale linearly with entries.
   Per-block placement time is flat (~4.5–7.5 ms per 50,000 blocks) for both,
   since both are `O(log entries)` lookup; the clear cost of more tokens is
   memory / metadata and build time, not lookup. Strategy 3's equal counts
   additionally need the coordinated token-stealing protocol on joins/leaves
   (modelled here by replaying joins; see the ring section).

Charts: `results/dynamo_strategies.png` — (a) uniform primary-replica max/avg
vs tokens/partitions per drive, (b) uniform replica-split busiest drive, (c)
Zipf 1.0 replica-split busiest drive; both strategies on a log-2 x axis with
the T = 256 default marked. `results/dynamo_strategies_cost.png` —
construction time and per-placement time vs tokens per drive. Raw numbers:
`results/dynamo_tokens.csv`.

### Data movement when one drive is added / removed (skew 0.5, seed 1)

| algorithm | add: blocks | remove: blocks | add: slots | remove: slots |
|---|---|---|---|---|
| ideal (drive-level) | 0.120 | 0.125 | – | – |
| modulo | 0.963 | 0.962 | 0.960 | 0.959 |
| rendezvous | 0.112 | 0.124 | 0.067 | 0.075 |
| statistical-rush | 0.239 | 0.278 | 0.101 | 0.119 |
| crush | 0.198 | 0.215 | 0.085 | 0.091 |
| adaptive-rendezvous | 0.150 | 0.150 | 0.106 | 0.103 |
| load-aware-rendezvous | 0.799 | 0.796 | 0.668 | 0.656 |
| bounded-load-ring | 0.168 | 0.181 | 0.105 | 0.111 |
| adaptive-crush | 0.257 | 0.249 | 0.114 | 0.108 |
| hot-set-rendezvous | 0.147 | 0.158 | 0.098 | 0.104 |
| greedy-load | 0.996 | 0.999 | 0.957 | 0.958 |
| consistent-ring | 0.114 | 0.121 | 0.068 | 0.072 |
| dynamo-balanced-ring | 0.133 | 0.138 | 0.062 | 0.065 |

(`bytes moved` equals `blocks moved` in this run because all block sizes are
equal; with size jitter the two diverge. The "remove" column removes the
largest-id, most recently joined drive, the inverse of the add. The
frequency-aware algorithms are refitted from scratch on the changed cluster,
so their movement includes re-adaptation.)

* Rendezvous, classic ring and balanced ring stay at the drive-level ideal
  (rendezvous 0.112/0.124, ring 0.114/0.121, balanced ring 0.133/0.138).
  Host-first RUSH-T and CRUSH move more (0.24–0.28 and 0.20–0.22) because
  adding a drive raises its whole host's weight and replica retries cascade.
* Frequency-aware reweighting costs modest extra movement: adaptive HRW
  0.150/0.150, hot-set HRW only 0.147/0.158 (HRW base 0.112/0.124 plus the
  5 % overlay), bounded-load ring 0.168/0.181 (forwarded blocks shift),
  adaptive CRUSH 0.257/0.249. Load-aware re-placement moves 0.799/0.796 of
  all blocks, and the global greedy oracle moves essentially everything
  (0.996/0.999) — the price of ignoring locality.
* Hot-set HRW is the standout trade-off: it matches the ideal load bound up
  to Zipf 1.0 while adding only ~0.035 of blocks of movement over plain HRW,
  versus ~0.69 extra for load-aware HRW.

### Heterogeneous drives (capacities 1, 2, 3, 4 TiB per host; 6 hosts × 4 drives; skew 0 and 1.0; 10 seeds)

Every value is mean ± sd over 10 seeds (seeds 1–10, 50,000 blocks each). Both
sides of each comparison are reported instead of a single ratio:

* **stored bytes per drive** — actual bytes vs capacity-fair bytes (that
  drive's weight share of all stored bytes), averaged over the six drives of
  each capacity class. The parenthesised fill ratio is actual ÷ fair.
  Averaging by capacity class avoids the noise of a worst-drive statistic
  (with heterogeneous drives the most-overfilled drive switches capacity
  class from seed to seed).
* **access load** — busiest drive's share of all accesses (replica-split,
  %) vs the equal per-drive share (`100/24 = 4.17 %`). The busiest drive is a
  max over 24 drives, so its sd across seeds is the hot-block lottery of
  where the hottest blocks land.

Stored bytes per drive (GiB), mean ± sd (fill ratio), skew 0:

| algorithm | 1 TiB (fair 9.8) | 2 TiB (fair 19.5) | 3 TiB (fair 29.3) | 4 TiB (fair 39.1) |
|---|---|---|---|---|
| modulo | 24.4 ± 0.1 (2.50) | 24.4 ± 0.1 (1.25) | 24.4 ± 0.1 (0.83) | 24.4 ± 0.1 (0.63) |
| rendezvous | 9.8 ± 0.1 (1.00) | 19.6 ± 0.1 (1.00) | 29.2 ± 0.1 (1.00) | 39.1 ± 0.1 (1.00) |
| statistical-rush | 9.8 ± 0.0 (1.00) | 19.5 ± 0.1 (1.00) | 29.3 ± 0.1 (1.00) | 39.1 ± 0.2 (1.00) |
| crush | 9.7 ± 0.0 (1.00) | 19.5 ± 0.1 (1.00) | 29.3 ± 0.1 (1.00) | 39.1 ± 0.1 (1.00) |
| adaptive-rendezvous | 24.4 ± 0.0 (2.50) | 24.4 ± 0.0 (1.25) | 24.4 ± 0.0 (0.83) | 24.4 ± 0.0 (0.62) |
| load-aware-rendezvous | 19.5 ± 0.1 (2.00) | 26.0 ± 0.0 (1.33) | 26.1 ± 0.0 (0.89) | 26.1 ± 0.0 (0.67) |
| bounded-load-ring | 12.2 ± 0.0 (1.25) | 24.4 ± 0.0 (1.25) | 30.5 ± 0.0 (1.04) | 30.5 ± 0.0 (0.78) |
| adaptive-crush | 24.4 ± 0.0 (2.50) | 24.4 ± 0.0 (1.25) | 24.4 ± 0.0 (0.83) | 24.4 ± 0.0 (0.63) |
| hot-set-rendezvous | 10.3 ± 0.1 (1.05) | 20.4 ± 0.1 (1.05) | 29.5 ± 0.1 (1.01) | 37.5 ± 0.1 (0.96) |
| greedy-load | 24.4 ± 0.0 (2.50) | 24.4 ± 0.0 (1.25) | 24.4 ± 0.0 (0.83) | 24.4 ± 0.0 (0.62) |
| consistent-ring | 9.9 ± 0.1 (1.01) | 19.4 ± 0.1 (0.99) | 29.5 ± 0.1 (1.01) | 38.9 ± 0.1 (1.00) |
| dynamo-balanced-ring | 9.5 ± 0.1 (0.98) | 20.1 ± 0.1 (1.03) | 29.4 ± 0.1 (1.00) | 38.6 ± 0.1 (0.99) |

At skew 1.0 the load-oblivious rows are unchanged (placement does not depend
on frequencies). The frequency-aware rows shift:

* `adaptive-rendezvous`: 23.6 ± 1.6 / 25.2 ± 2.3 / 23.9 ± 2.9 / 25.0 ± 2.0 GiB
  (fills 2.42 / 1.29 / 0.82 / 0.64).
* `adaptive-crush`: 22.8 ± 1.9 / 24.4 ± 1.4 / 24.8 ± 2.3 / 25.7 ± 1.6 GiB
  (fills 2.33 / 1.25 / 0.85 / 0.66).
* `load-aware-rendezvous`: 19.5 ± 0.1 / 27.7 ± 1.7 / 25.2 ± 0.8 /
  25.3 ± 0.8 GiB (fills 2.00 / 1.42 / 0.86 / 0.65).
* `bounded-load-ring`: 11.6 ± 0.1 / 23.3 ± 0.1 / 32.1 ± 0.7 / 30.6 ± 0.6 GiB
  (fills 1.19 / 1.19 / 1.10 / 0.78).
* `hot-set-rendezvous`: 10.3 ± 0.1 / 20.1 ± 0.1 / 29.0 ± 0.1 / 38.3 ± 0.1 GiB
  (fills 1.05 / 1.03 / 0.99 / 0.98).
* `greedy-load`: 24.1 ± 0.0 / 24.5 ± 0.0 / 24.5 ± 0.0 / 24.5 ± 0.0 GiB
  (fills 2.46 / 1.26 / 0.84 / 0.63).

Full data: `results/heterogeneous_bytes.csv`.

Access load: busiest drive (% of all accesses, mean ± sd) vs equal share 4.17 %:

| algorithm | skew 0 | skew 1.0 | skew-0 load Gini | skew-1 load Gini |
|---|---|---|---|---|
| modulo | 4.28 ± 0.03 | 7.58 ± 0.79 | 0.0069 | 0.1632 |
| rendezvous | 6.73 ± 0.04 | 8.54 ± 0.98 | 0.2510 | 0.2948 |
| statistical-rush | 6.76 ± 0.03 | 9.12 ± 1.35 | 0.2519 | 0.2952 |
| crush | 6.75 ± 0.03 | 8.47 ± 0.91 | 0.2522 | 0.2949 |
| adaptive-rendezvous | 4.17 ± 0.00 | 6.18 ± 0.69 | 0.0001 | 0.0854 |
| load-aware-rendezvous | 4.45 ± 0.01 | 4.59 ± 0.06 | 0.0506 | 0.0801 |
| bounded-load-ring | 5.21 ± 0.00 | 4.97 ± 0.03 | 0.1563 | 0.1337 |
| adaptive-crush | 4.17 ± 0.00 | 6.14 ± 0.64 | 0.0004 | 0.0899 |
| hot-set-rendezvous | 6.41 ± 0.03 | 4.75 ± 0.10 | 0.2326 | 0.1050 |
| greedy-load | 4.17 ± 0.00 | 4.17 ± 0.00 | 0.0000 | 0.0000 |
| consistent-ring | 6.78 ± 0.04 | 8.69 ± 1.11 | 0.2532 | 0.2920 |
| dynamo-balanced-ring | 6.77 ± 0.04 | 8.21 ± 0.68 | 0.2512 | 0.2833 |

Full data: `results/heterogeneous_load.csv`.

What changes with drive capacities:

* **Capacity-weighted load-oblivious algorithms honour weights on both
  resources.** Rendezvous, RUSH-T, CRUSH and the two rings put 9.5–9.9 /
  19.4–20.1 / 29.2–29.5 / 38.6–39.1 GiB on the four classes (fill 0.98–1.03),
  and their access load is therefore proportional to capacity too: the
  busiest (4 TiB) drive carries 6.73–6.78 % at skew 0 — 1.6× the 4.17 %
  equal-per-drive share. Modulo ignores weights: 24.4 GiB on every drive
  (1 TiB drives at 2.5× fair bytes), but its *per-drive* load is equal.
* **Equal-load frequency-aware methods ignore capacity weights.** Adaptive
  HRW, adaptive CRUSH and greedy LPT hit 4.17 % per-drive load at skew 0 but
  consequently put 24.4 GiB on every drive — a 1 TiB drive holds as many
  bytes as a 4 TiB one (fill 2.50 / 1.25 / 0.83 / 0.62). Load-aware HRW is
  only slightly better on bytes (fill 2.00 / 1.33 / 0.89 / 0.67) because its
  6-candidate HRW lists still see weights, while at skew 1 it is nearly
  balanced (4.59 %). Greedy still hits 4.17 % at skew 1, at the same byte
  cost.
* **Hot-set HRW inherits capacity-fair bytes from its HRW cold majority.**
  Because 95 % of blocks keep weighted HRW placement, bytes stay at fill
  1.05 / 1.05 / 1.01 / 0.96 (skew 0) and 1.05 / 1.03 / 0.99 / 0.98 (skew 1),
  with byte drift no worse than plain HRW. Its load is capacity-proportional
  at uniform access (6.41 %, slightly better than classic 6.73–6.78) and
  drops to 4.75 % at skew 1.
* **The bounded-load ring trades between the two objectives.** Its access
  cap wants 4.17 % per drive, its byte cap wants capacity-fair bytes; with
  capacity-weighted ring homes those conflict, and the least-overfill
  fallback lands in between: 5.21 % load and fill 1.25 / 1.25 / 1.04 / 0.78
  at skew 0, 4.97 % and 1.19 / 1.19 / 1.10 / 0.78 at skew 1. It is the only
  method here that improves both classic load (6.77 %) and classic bytes by
  a wide margin, though it satisfies neither ideal exactly.
* At skew 1.0 the busiest-drive loads of the load-oblivious weighted
  algorithms are 8.2–9.1 % with a seed-to-seed sd of 0.7–1.4 percentage
  points: their differences (about one sd) are hot-block lottery, not a
  systematic ranking, and their load Gini values are all 0.28–0.30. Only the
  frequency-aware variants separate clearly (greedy 4.17 %, load-aware
  4.59 %, hot-set 4.75 %, bounded ring 4.97 %, adaptive variants 6.1–6.2 %).

Charts: `results/heterogeneous_uniform_bytes.png` and
`results/heterogeneous_uniform_load.png` (6 groups: striped ideal + the five
uniform-assuming algorithms, including the balanced ring), and
`results/heterogeneous_frequency_bytes.png`
and `results/heterogeneous_frequency_load.png` (7 groups: striped ideal + the
six frequency-aware algorithms). Bytes figures: 4 bars per group = 1, 2, 3,
4 TiB drive classes (light → dark), stacked with skew 0 on top and skew 1.0
at the bottom. Load figures: striped equal-share bar first, then each
algorithm's busiest-drive load, stacked the same way.

Takeaways:

1. **Uniform-assuming ≠ uniform-load, and the workload shape decides how bad
   it gets.** At uniform access the non-ring uniform-assuming algorithms are
   at 4.25–4.28 % (1.02–1.03× the 4.17 % equal share; balanced ring 4.38 %).
   Zipf 0.7 is mild: 4.64–4.78 %. Zipf 1.0: 6.96–7.55 %. Zipf 1.2:
   10.2–11.4 % (2.45–2.75×), where the hottest block alone is ~20 % of all
   accesses. At Zipf ≥ 1 the seed-to-seed sd (0.5–2.0 points) exceeds the
   differences between these algorithms: they are not meaningfully ranked
   against each other under strong skew.
2. **YCSB hotspot is the friendly kind of skew.** Although 20 % of blocks
   carry 80 % of accesses, the hot set has 10,000 blocks, so the load
   averages out: the non-ring uniform-assuming algorithms' busiest drive is
   4.31–4.37 % (balanced ring 4.44 %, Strategy-1 ring 4.51 %), as good as
   uniform. It is the flat head
   (hottest block 0.01 %) that makes this easy — exactly Dynamo §6.2's
   "enough keys in the popular end" assumption, in contrast with Zipf 1.2
3. **Frequency-aware placement spans a real design space now, not one
   trick.** Five new frequency-aware methods were added besides adaptive and
   load-aware HRW:
   * *adaptive reweighting* (HRW and CRUSH) is simple and needs no structural
     change, but saturates: 5.77 % at Zipf 1.0 for HRW, 6.16 % for CRUSH
     (CRUSH is hurt by host coupling/retries), and it drifts to 34–35 GiB on
     the worst drive at Zipf 1.0–1.2.
   * *power-of-m selection* (load-aware HRW) and the *global greedy oracle*
     hit the theoretical lower bound on every workload — 4.17 % through
     Zipf 1.0 and 6.64 % at Zipf 1.2, the latter being the hard bound
     `hottest_block / 3`. Greedy also avoids the 42.2 GiB cold-block pile-up
     that load-aware HRW gets at Zipf 1.2 (27.9 GiB), but moves essentially
     all blocks on resize (0.996/0.999 vs 0.799/0.796) and is centralised.
   * *the hot-set overlay* (top 5 % re-placed, 95 % plain HRW) is the best
     balance-for-movement trade-off: it matches the 4.17 % bound on four of
     five workloads, reaches 7.03 % at Zipf 1.2 (better than every
     load-oblivious and reweighting method), keeps bytes at 24.4–25.9 GiB,
     and moves only 0.147/0.158 of blocks on add/remove (vs 0.112/0.124 for
     plain HRW and 0.799/0.796 for load-aware HRW).
   * *the bounded-load ring* (CHBL with access + byte budgets, c = 1.02) is
     the best ring-compatible option: 4.57 % at Zipf 1.0 and 6.64 % at
     Zipf 1.2 with worst-drive bytes 26.8–27.9 GiB and movement 0.168/0.181.
     Its uniform cap (4.25 %) is slightly worse than the reweighting/greedy
     methods' 4.17 %, and its uniform-load Gini (0.0146) equals the balanced
     ring's — it guarantees a ceiling rather than equalising further. Its
     advantage is boundedness and byte safety, not the lowest Gini.
4. **Dynamo Strategy 3 fixes only the primary token-arc variance — and the
   sweep shows exactly how much that is worth.** At equal metadata
   (T = 256 entries/drive) Strategy 3 gives 4.38 % vs 4.47 % busiest drive
   and Gini 0.0146 vs 0.0248 for Strategy 1, with primary max/avg 1.04 vs
   1.14; Strategy 3 at 256 entries already matches Strategy 1 at 1,024
   entries on replica-split balance (both 4.38 %, Gini 0.0146 vs 0.0144).
   But at T = 1–4 the replica-walk noise makes Strategy 3 no better on
   replica-split load, at Zipf 1.0 neither strategy benefits from tokens at
   all, and Strategy 3's owner-table build is ~15–19× slower in this Python
   emulator (9.8 ms vs 0.64 ms at the default; 128 ms vs 6.6 ms at 98,304
   entries). Most of the *replica-split* gain of Strategy 3 at large T comes
   simply from having enough tokens; its unique effect is on the primary
   layer, which is what Dynamo §6.2 is about. (In the other charts Strategy 3
   is consequently grouped with the uniform-assuming algorithms; Strategy 1
   appears only here.)
5. **Hierarchical (host-first) algorithms move more data on drive add/remove
   than drive-level ones**, because adding a drive raises its whole host's
   weight (pull-in from other hosts) and replica-slot retries cascade:
   RUSH-T 0.239/0.278, CRUSH 0.198/0.215, adaptive CRUSH 0.257/0.249.
   Rendezvous (0.112/0.124), the classic ring (0.114/0.121) and the balanced
   ring (0.133/0.138) stay closest to the drive-level ideal (0.120/0.125);
   the balanced ring's primary layer moves exactly the ideal share, with the
   extra coming from replica walks near partitions whose owner changed.
6. **With heterogeneous drives, "equal access load per drive" and "bytes ∝
   capacity" conflict, and the new variants expose the trade-off cleanly.**
   Capacity-weighted load-oblivious algorithms satisfy bytes ∝ capacity
   (fill 0.98–1.03) at the cost of a 4 TiB drive carrying 6.7–6.8 % of
   accesses at uniform access. Equal-load frequency-aware algorithms
   (adaptive HRW/CRUSH, greedy) hit 4.17 % load but fill every drive with
   24.4 GiB regardless of capacity (1 TiB drives at 2.50× fair). The hot-set
   overlay stays close to capacity-fair bytes (fill ≤ 1.05) and improves
   classic load only mildly at uniform (6.41 % vs 6.73–6.78 %), though it is
   strong under skew (4.75 % at Zipf 1.0). The bounded-load ring lands in
   between on both objectives (5.21 % load, fill 1.25 / 1.25 / 1.04 / 0.78 at
   skew 0; 4.97 % and 1.19 / 1.19 / 1.10 / 0.78 at skew 1).

## Limitations / next steps

* **Static only.** No request arrivals, queues or service times yet, so no
  latency/throughput numbers; load is an expected-access-share metric. The
  natural next stage is a discrete-event layer (per-drive M/G/1-ish queues,
  skewed arrivals, hot-set shifts over time) reusing the same placement objects.
* **Static popularity.** All six frequency-aware algorithms are fitted to one
  population; drift of popularity is not modelled. A shifting hot set (new
  blocks becoming hot, old blocks cooling) would need the time axis — e.g. a
  two-epoch experiment where the hot window jumps to the next set of blocks,
  measuring how fast each frequency-aware algorithm re-adapts and how many
  blocks it moves. The hot-set overlay is a step toward bounded migration
  (only the top 5 % can move), but the hot set itself is static here.
* **Oracle knowledge.** Adaptive HRW/CRUSH, load-aware HRW, hot-set HRW and
  greedy LPT all use the exact frequency vector; bounded-load ring uses it
  only for hottest-first ordering. A realistic deployment would estimate
  frequencies from access counters and re-fit periodically, adding estimation
  error and re-adaptation cost.
* **Centralised greedy.** `greedy-load` needs global frequency knowledge and
  a single coordinator and moves essentially every block on topology change;
  it is an upper-bound reference, not a deployable distributed function.
  Similarly, adaptive HRW/CRUSH and load-aware HRW are periodic-rebalancing
  oracles rather than stateless hashes.
* **Bounded-load ring nuances.** It is the classic forwarding construction;
  Chen, Coleman and Shrivastava (AAAI 2021, "Revisiting Consistent Hashing
  with Bounded Loads") note cascading overflow under adversarial / bursty
  insertions, which an online version would have to address. Its dual access + byte caps are soft
  bounds: when one hot block's `freq/R` exceeds the access cap, or when load
  and capacity-fair byte targets conflict (heterogeneous drives), the
  least-overfill fallback can exceed both caps. Inserting hottest-first also
  assumes the frequency ranking is known.
* **Hot-set overlay and capacities.** At `hot_fraction = 5 %` the overlay
  inherits HRW's capacity-proportional load under heterogeneous drives at
  uniform access (6.41 %); equalising per-drive load there would need a much
  larger hot fraction or a different cold baseline.
* **Homogeneous drive speeds.** All drives are assumed equally fast; weights
  only express capacity shares for replica selection. A per-drive speed factor
  in the load target is a one-line extension of `balance_stats`.
* **Topology changes** are only single add/remove of a drive inside existing
  hosts. `grown_cluster` adds the next drive id to the host with the fewest
  drives; `shrunk_cluster` removes the largest-id (most recently joined) drive.
  Adding/removing a whole host is supported by the cluster API but is where
  the rebuilt RUSH tree and the retry cascades would show even larger
  movement. For `dynamo-balanced-ring`, removing a drive that is *not* the
  most recently joined one replays a different join history and therefore
  overstates movement compared with a stateful Dynamo (noted in its module
  docstring).
* **Dynamo §6.2 is about token variance, not popularity skew.** The sweep
  confirms Strategy 3's primary-layer benefit and quantifies its cost; under
  Zipf 1.0 neither strategy spends tokens usefully. Dynamo's own §6.2
  measurements (imbalance ratio over 30-minute windows, low vs high request
  load, latency) need the event-driven layer.
* **Heterogeneous drives expose a trade-off.** Capacity-weighted algorithms
  put bytes *and* access load proportional to capacity, while equal-load
  frequency-aware algorithms put the same bytes on a 1 TiB drive as on a
  4 TiB one. Neither objective dominates if drive bandwidth per TiB is
  unknown; a capacity-aware load target or a fill-level penalty in the greedy
  choice would let the frequency-aware algorithms trade between the two.
* Capacity is measured, not enforced: the greedy or equal-load algorithms can
  put more bytes on a drive than its capacity-proportional share (with
  homogeneous drives they still balance bytes well because they also balance
  replica-slot counts).
* **Seed variance in the load figures.** The workload comparison averages 8
  seeds (`--workload-seeds N`), the heterogeneous-drive experiment 10
  (`--hetero-seeds N`) and the Dynamo sweep 8 (`--dynamo-seeds N`). The
  topology experiment and the per-drive profiles still use a single seed
  (seed 1).
* No rack-level replica rules (the `rack` field exists but is unused);
  CRUSH rules are hard-coded to "host then drive".

## Project layout

```
fshash/
  hashing.py          64-bit mixing primitives (SplitMix64), salts, uniforms
  cluster.py          Drive / Cluster / make_cluster, topology changes
  workload.py         Workload, uniform / Zipf / hotspot generation, presets
  metrics.py          Gini, balance stats, per-drive load/capacity, movement
  emulator.py         run_algorithm(s), topology_experiment, tables
  algorithms/
    base.py           PlacementAlgorithm interface, shared top-k host filter
    modulo.py  ring.py  balanced_ring.py  hrw.py  statistical.py  crush.py
    load_aware.py  bounded_ring.py  adaptive_crush.py  hot_set.py  greedy_load.py
tests/                pytest suite (126 tests: invariants, movement, metrics, variants)
run_experiments.py    experiment driver + matplotlib plots
theory_check.py       theoretical floors / token-arc predictions vs results/*.csv
REFERENCES.md         papers, original implementations, theory vs measured numbers
results/              generated CSVs, PNGs, run log
```
