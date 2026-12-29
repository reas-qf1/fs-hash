# References, original implementations, and theory checks

This file collects, for every algorithm and workload model in the emulator:

1. the reference paper (full citation + link);
2. the original or closest reference implementation (and what our emulator
   does differently);
3. the theoretical guarantees / numbers the paper provides, and — where the
   theory maps onto our setup — the predicted number side by side with what
   we measured.

Everything in the "theory vs measured" tables can be reproduced with
`.venv/bin/python theory_check.py` (Monte Carlo floors, reading
`results/*.csv`). The measured numbers are the same ones in `README.md` and
`results/` (24 drives = 6 hosts × 4, R = 3, 50,000 blocks, 8 seeds unless
noted).

## Quick index

| repo algorithm | reference paper | original / reference implementation | explicit theory numbers? |
|---|---|---|---|
| `modulo` | none (baseline `hash mod N`) | none | no; random-assignment multinomial floor only |
| `consistent-ring` (Dynamo Strategy 1) | Karger et al., STOC 1997; DeCandia et al., SOSP 2007 §6.2 | Apache Cassandra vnode ring (Dynamo itself closed) | yes: token-arc distribution `Beta(T,(N-1)T)`; CV ≈ 1/√T; Dynamo Fig. 8 measurements |
| `dynamo-balanced-ring` (Strategy 3) | DeCandia et al., SOSP 2007 §6.2 | no public original (Dynamo closed-source); emulator uses join-replay owner table | yes: primary = binomial floor (E[max/avg] ≈ 1.043); Q/S tokens/node; metadata O(Q) |
| `rendezvous` (HRW) | Thaler & Ravishankar, IEEE/ACM ToN 1998 | no official code; reference algorithms in public libraries | yes: random-uniform per key → binomial floor; minimal disruption (only keys selecting a new drive move) |
| `statistical-rush` (RUSHT) | Honicky & Miller, IPDPS 2004 | no official public code located; paper gives pseudocode | empirical only: lookup O(log sub-clusters); disk removal ≈ 3× optimal moves; "deviation difficult to quantify" |
| `crush` | Weil et al., SC 2006 | Ceph `src/crush` (original authors' production implementation) | yes: mean `n p_i`, sd `√(n p_i(1-p_i))`; movement lower bound `Δw/W`; hierarchy adds movement |
| `adaptive-rendezvous`, `adaptive-crush` | none for the feedback loop itself; weighted HRW / Ceph reweight-by-utilization | this repo; Ceph `reweight-by-utilization` for the CRUSH analogy | no theoretical bound; fixed-weight HRW/CRUSH theory applies only before adaptation |
| `load-aware-rendezvous` (power of m choices) | Azar et al., STOC 1994 / SICOMP 1999; Mitzenmacher, IEEE TPDS 2001 | this repo; concept has no canonical code | yes for unit balls: d choices → max load `m/n + O(log log n)` (`ln ln n / ln d + O(1)`); no closed form for weighted replicated blocks |
| `greedy-load` (global LPT) | Graham, SIAM J. Appl. Math. 1969 | this repo; standard scheduling greedy | yes for identical-machine LPT: makespan ≤ `(4/3 − 1/(3m))·OPT`; not directly applicable to replicated/host-constrained blocks |
| `bounded-load-ring` (CHBL) | Mirrokni, Thorup & Zadimoghaddam, SODA 2018; follow-up Chen, Coleman & Shrivastava, AAAI 2021 | Google production code not public; public Go reimplementations exist | yes: max load ≤ `⌈c·m/n⌉`; moves within `O(1/ε²)` of optimal for ε ≤ 1; `1+O(log c/c)` for c ≥ 2 |
| `hot-set-rendezvous` | none (our hybrid of HRW + power-of-m greedy); related: PopRing (2018), D-HASH (2026) | this repo | only the trivial bound: ≤ `hot_fraction` of blocks differ from HRW |
| workloads (`zipf`, `hotspot`) | YCSB (Cooper et al., SoCC 2010); Zipf generator (Gray et al., SIGMOD 1994) | YCSB Java generators (`HotspotIntegerGenerator`, `ScrambledZipfianGenerator`, `ZipfianGenerator`) | YCSB defaults: hotspot 20 %/80 %, Zipfian θ = 0.99 |

## 1. Algorithm references and original implementations

### 1.1 `modulo` (baseline)

No paper; naive `hash(block) mod N` with replicas on the following drives.
There is no original implementation. Under a uniform hash it behaves like
random assignment (binomial/multinomial load, see §2.1).

### 1.2 `consistent-ring` — Dynamo Strategy 1 / Cassandra

* David Karger, Eric Lehman, Tom Leighton, Rina Panigrahy, Matthew Levine,
  Daniel Lewin. "Consistent Hashing and Random Trees: Distributed Caching
  Protocols for Relieving Hot Spots on the World Wide Web." STOC 1997,
  pp. 654–663. DOI [10.1145/258533.258660](https://doi.org/10.1145/258533.258660).
  PDF: <https://www.cs.princeton.edu/courses/archive/fall09/cos518/papers/chash.pdf>
* Giuseppe DeCandia, Deniz Hastorun, Madan Jampani, Gunavardhan Kakulapati,
  Avinash Lakshman, Alex Pilchin, Swaminathan Sivasubramanian, Peter
  Vosshall, Werner Vogels. "Dynamo: Amazon's Highly Available Key-value
  Store." SOSP 2007, §6.2 "Ensuring Uniform Load Distribution", Figure 8.
  DOI [10.1145/1294261.1294281](https://doi.org/10.1145/1294261.1294281).
  PDF: <https://www.cs.cornell.edu/courses/cs5414/2017fa/papers/dynamo.pdf>
* **Original / reference implementation:** Apache Cassandra's vnode ring
  (Dynamo itself never released code). Cassandra docs, "Dynamo" architecture:
  <https://cassandra.apache.org/doc/latest/cassandra/architecture/dynamo.html>;
  source entry point
  [`Murmur3Partitioner.java`](https://github.com/apache/cassandra/blob/trunk/src/java/org/apache/cassandra/dht/Murmur3Partitioner.java)
  and the rest of `src/java/org/apache/cassandra/dht/`. Cassandra's
  `num_tokens` is our `vnodes_per_drive`. Our hash is SplitMix64 with
  deterministic salts instead of Murmur3, and our replica rule is the
  host-aware clockwise walk.
* **Theory / numbers in the papers:** the original consistent-hashing paper
  is about the 1/(N+1) disruption property, not token-arc variance; the
  variance model comes from Dynamo §6.2. With T random tokens per node, the
  fraction of the ring owned by one node is the sum of T spacings of N·T
  uniform points, i.e. `Beta(T, (N−1)T)` with mean 1/N and
  `CV = sqrt((N−1)/(N·T + 1)) ≈ 1/sqrt(T)` (derived here; same scaling Dynamo
  states qualitatively). Dynamo's Figure 8 reports measured efficiency
  (mean load / max load) for S = 30 nodes and N = 3 replicas: Strategy 3 has
  the best efficiency, Strategy 2 the worst, and Strategy 3 needs three
  orders of magnitude less per-node metadata than Strategy 1. The number of
  in-memory tokens per node is T·N (O(T·N)).
* **Measured vs theory:** see §2.2. At T = 256 the primary max/avg is
  1.138 ± 0.018 vs arc-only `E[max/avg] = 1.126 ± 0.031` plus finite-block
  noise; at T = 4096 it is 1.054 ± 0.014 vs 1.030 ± 0.008 plus the 50k-block
  binomial floor (1.043). At T = 1–8 the deterministic token layout of our
  fixed cluster is one draw from the arc distribution (theory sd 0.96 at
  T = 1), so the measured 3.286 is within one layout sd of 3.76.

### 1.3 `dynamo-balanced-ring` — Dynamo Strategy 3

* Same Dynamo paper, §6.2: "Strategy 3: Q/S tokens per node, equal-sized
  partitions"; Q equally sized partitions, each node owns Q/S tokens; joins
  steal tokens so the property is preserved.
  <https://www.cs.cornell.edu/courses/cs5414/2017fa/papers/dynamo.pdf>
* **Original / reference implementation:** none public (Dynamo was
  proprietary; DynamoDB is closed). The emulator's `_build_owner_table()`
  is our stateless stand-in: replay joins in ascending drive-id order,
  apportion Q by weight, draw target token positions and steal partitions
  from over-target owners (documented in
  `fshash/algorithms/balanced_ring.py`). Real Dynamo coordinates token
  stealing on each membership change and does not need history replay.
* **Theory / numbers:** primary layer has no token-variance term: each node
  owns exactly `Q/S` of the equal partitions, i.e. exactly 1/N of the hash
  space, so primary load is only the hash sampling of blocks into bins
  (`Binomial(n, 1/N)` for n blocks; see §2.1: E[primary max/avg] = 1.043,
  busiest primary 4.35 %). Replicas add the preference-walk noise
  `~1/sqrt(Q/S)` per slot (derived/observed here, no closed form in Dynamo).
  Dynamo's own measurement is Figure 8 (30 nodes, N = 3, same metadata):
  Strategy 3 best, three orders of magnitude less metadata than Strategy 1.
* **Measured vs theory:** S3 primary max/avg is 1.037–1.050 for every
  T = 1…4096 (mean ≈ 1.042), matching the binomial floor 1.043. At
  T = 256 it is 4.38 ± 0.03 % versus S1's 4.47 ± 0.03 % on replica-split
  busiest drive (Gini 0.0146 vs 0.0248; worst drive 25.68 vs 26.19 GiB);
  S3 at T = 256 already matches S1 at T = 1024 (both 4.38 % busiest,
  Gini 0.0146 vs 0.0144) — about 4× fewer entries for equal replica-split
  balance in our setup, the same direction as Dynamo's "three orders of
  magnitude less metadata" claim (their comparison is against a different
  configuration and counts metadata differently). At T = 1–4 the
  replica-walk noise makes S3 no better than S1 on replica-split load;
  at Zipf 1.0 neither strategy benefits from tokens.

### 1.4 `rendezvous` — Highest Random Weight (HRW)

* David G. Thaler, Chinya V. Ravishankar. "Using Name-Based Mappings to
  Increase Hit Rates." IEEE/ACM Transactions on Networking 6(1):1–14, 1998.
  DOI [10.1109/90.663936](https://doi.org/10.1109/90.663936).
  PDF: <https://www.microsoft.com/en-us/research/wp-content/uploads/2017/02/HRW98.pdf>
  (also <http://cs.ucr.edu/~ravi/Papers/Jrnl/HRW98.pdf>).
* **Original / reference implementation:** no official code release; the
  paper specifies HRW and its weighted variant with pseudocode. Public
  libraries: [`dgryski/go-rendezvous`](https://github.com/dgryski/go-rendezvous),
  [`farazdagi/hrw-hash`](https://github.com/farazdagi/hrw-hash),
  [`nspcc-dev/hrw`](https://github.com/nspcc-dev/hrw). Our `_scores()` uses
  the exponential-race form `ln(u)/weight` (same distribution as HRW's
  `u^(1/weight)` ranking), SplitMix64, and host-distinct top-R selection.
* **Theory:** each key maps to server i with probability proportional to its
  weight (uniform 1/N for equal weights), independently across keys, and
  adding/removing a drive only moves keys that select it — the per-replica
  lower bound `1/(N+1)` for add and `1/N` for remove. No explicit max-load
  formula is given; the mapping is an i.i.d. uniform assignment, so the
  binomial floor of §2.1 applies.
* **Measured vs theory:** uniform-access replica-split busiest 4.27 ± 0.02 %
  vs predicted host-aware floor 4.265 % (i.i.d. 4.269 %); primary max/avg
  1.050 ± 0.010 vs predicted 1.043 ± 0.010. Movement 0.112/0.124 blocks on
  add/remove vs ideal 0.120/0.125 (0.93×/0.99×).

### 1.5 `statistical-rush` — RUSHT

* R. J. Honicky, Ethan L. Miller. "Replication Under Scalable Hashing: A
  Family of Algorithms for Scalable Decentralized Data Distribution."
  IPDPS 2004. DOI [10.1109/IPDPS.2004.1303042](https://doi.org/10.1109/IPDPS.2004.1303042).
  PDF: <https://ssrc.us/media/pubs/a85b95d7c5b7deb9e11da8ad64bf2a82f3266590.pdf>
  (author page: <https://ssrc.us/pub/honicky-ipdps04.html>).
* **Original / reference implementation:** no official public code located;
  the paper gives pseudo-code (RUSHP/RUSHR/RUSHT, Figures 2–3). CRUSH (the
  Ceph paper) compares against RUSHT. Our implementation keeps the normalised
  host-tree decisions but replaces the prime-modulus drive choice inside a
  host with weighted rendezvous, and adds retries for host-distinct replicas
  (RUSHT itself does not enforce distinct hosts — the paper lists that as a
  drawback).
* **Numbers in the paper:** distribution experiment (10,000 objects × 4
  replicas over 3 sub-clusters of 5 disks, weights 1:2:4): all RUSH variants
  place objects "almost exactly according to the appropriate weight" in
  Figure 6, but the paper explicitly says the deviation "depends on several
  complex factors and is therefore difficult to quantify". Lookup for RUSHT
  is O(log #sub-clusters); less than 1 µs for up to 100 sub-clusters on a
  2.8 GHz Pentium 4. Reorganization (6 sub-clusters × 4 disks, 10,000 objects
  × 4 replicas): RUSHT is "slightly sub-optimal, but consistently within a
  small constant factor of the optimal"; for removing a single disk RUSHR
  and RUSHT move "about three times as many objects as the optimal number".
* **Measured vs paper:** uniform replica-split busiest 4.27 ± 0.03 % (floor
  4.265 %), primary max/avg 1.048 ± 0.013 (floor 1.043). Movement on single
  drive add/remove: 0.239/0.278 blocks = 2.00×/2.22× the ideal 0.120/0.125
  (replica slots 2.5–2.9× the 1/(N+1) lower bound) — the same order as the
  paper's "about three times optimal" for disk removal. Our cluster is
  host-first (6 hosts × 4 drives) with R = 3, so this is an order-of-magnitude
  comparison, not the same experiment.

### 1.6 `crush`

* Sage Weil, Scott A. Brandt, Ethan L. Miller, Carlos Maltzahn. "CRUSH:
  Controlled, Scalable, Decentralized Placement of Replicated Data." SC 2006.
  DOI [10.1109/SC.2006.19](https://doi.org/10.1109/SC.2006.19).
  PDF: <https://ceph.io/assets/pdfs/weil-crush-sc06.pdf>.
* **Original / reference implementation:** Ceph, `src/crush/` (the authors'
  production implementation): <https://github.com/ceph/ceph/tree/main/src/crush>
  (`crush.c`, `mapper.c`, `builder.c`, `crush.h`). Our emulator is a
  two-level root → host → drive straw hierarchy. Two deliberate deviations:
  we use modern Ceph **straw2** scores `ln(u)/weight` instead of the
  original 2006 straw score `f(w)·hash` (the original is strongly biased
  toward heavy items, which we measured directly: ~20 % of blocks moved for
  one added drive); and host-collision retries are host-distinct by
  construction (CRUSH's `r` retry counter).
* **Theory / numbers in the paper:** with n objects and device weight share
  `p_i = w_i/W`, expected utilization is `n p_i` with standard deviation
  `sqrt(n p_i (1 − p_i))` (binomial model; Ceph reports matching it
  empirically, §4.1.1 of the paper). Movement when weights change has lower
  bound `Δw/W` per replica layer; hierarchy height h increases movement,
  with conservative asymptotic upper bound `h·Δw/W` (Figure 3 discussion).
  Figure 5 (7,290 devices, four levels, 9×9×9×10) reports movement factor
  `m_actual/m_optimal` with 1 = optimal: straw buckets are near the optimal
  end, tree buckets are slightly less efficient but "almost 25 % better than
  plain RUSHT", and larger weight changes are more efficient. The paper also
  notes an overload-protection mechanism (straw bucket hashing with `r`
  retries) rather than load caps.
* **Measured vs theory:** uniform-access primary max/avg 1.0435 ± 0.0113 vs
  binomial floor 1.043 ± 0.010; replica-split busiest 4.25 ± 0.03 % vs
  floor 4.265 %. Movement factor (blocks) is 0.198/0.120 = 1.65× on add and
  0.215/0.125 = 1.72× on remove (replica slots 2.1–2.2× the per-slot lower
  bound); CRUSH moves 17–22 % fewer blocks than RUSH-T on the same topology,
  comparable to the paper's tree-bucket "almost 25 % better than plain
  RUSHT". Our hierarchy is only two levels (root → host → drive) and only
  one drive changes, so absolute movement factors are not directly
  comparable to the 7,290-device sweep.

### 1.7 `adaptive-rendezvous` and `adaptive-crush`

* No paper for these feedback loops; they are this repo's additions
  (`FrequencyAdaptiveRendezvous`, `AdaptiveCrush`).
* **Related theory / primitives:** weighted rendezvous/hashing:
  Christian Schindelhauer, Gunnar Schomaker. "Weighted Distributed Hash
  Tables." SPAA 2005, pp. 218–227.
  DOI [10.1145/1073970.1074008](https://doi.org/10.1145/1073970.1074008).
  The weight calibration `w_eff ← w_eff · (target/load)^step` is a damped
  multiplicative feedback controller — no convergence theorem is claimed.
* **Implementation reference for the CRUSH analogue:** Ceph's
  `reweight-by-utilization` control command adjusts OSD weights when
  utilization is above/below the average (default ±20 % band, max change
  0.05, documented at
  <https://docs.ceph.com/en/latest/rados/operations/control/>). It is a
  storage-utilization mechanism in Ceph, not an access-load oracle; our
  `adaptive-crush` applies the same idea to access load.
* **Measured / limits:** adaptive HRW reaches 5.77 ± 0.36 % at Zipf 1.0 and
  9.03 ± 0.60 % at Zipf 1.2 (vs 7.0–7.6 and 10.3–11.4 for uniform-assuming
  algorithms), adaptive CRUSH 6.16 ± 0.61 % and 9.46 ± 0.93 %; both saturate
  and drift to 34.4–35.0 GiB on the worst drive at Zipf 1.0–1.2. These are
  empirical observations; neither has a theoretical guarantee.

### 1.8 `load-aware-rendezvous` — power-of-m choices

* This repo's `LoadAwareRendezvous` (m = 6 HRW candidates on distinct hosts,
  hottest-first greedy placement with `freq/R` charged per replica).
* **Theory it draws on:**
  * Yossi Azar, Andrei Z. Broder, Anna R. Karlin, Eli Upfal. "Balanced
    Allocations." SIAM Journal on Computing 29(1):180–200, 1999 (STOC 1994).
    DOI [10.1137/S0097539795288490](https://doi.org/10.1137/S0097539795288490).
  * Michael Mitzenmacher. "The Power of Two Choices in Randomized Load
    Balancing." IEEE Transactions on Parallel and Distributed Systems
    12(10):1094–1104, 2001. DOI
    [10.1109/71.963420](https://doi.org/10.1109/71.963420). PhD thesis:
    <https://www.eecs.harvard.edu/~michaelm/postscripts/mythesis.pdf>.
  * Michael Mitzenmacher, Andréa W. Richa, Ramesh Sitaraman. "The Power of
    Two Random Choices: A Survey of Techniques and Results." Handbook of
    Randomized Computing, 2001.
* **Original implementation:** the balanced-allocation literature has no
  canonical code; it is a conceptual algorithm. Our implementation is
  `fshash/algorithms/load_aware.py`, with host-distinct candidates and
  weighted access shares (not in the papers).
* **Theory numbers:** for n unit-weight balls thrown into n bins, one random
  choice gives max load `Θ(log n / log log n)` above the mean (w.h.p.), while
  d ≥ 2 choices gives max load `ln ln n / ln d + O(1)` (two choices:
  `ln ln n / ln 2 + O(1)`); with m balls, the maximum is
  `m/n + O(log log n)` for d = 2. Our setting has weighted balls
  (`freq/R`), replicas constrained to distinct hosts and candidates from HRW
  rankings, so the classical bound is a qualitative guide only. The exact
  model-specific lower bound is
  `max_drive_load ≥ max(1/N, f_max/R)` (pigeonhole + hottest block's R
  replicas; derived in this repo), where `f_max` is the hottest block's
  access share.
* **Measured vs theory:** `load-aware-rendezvous` and `greedy-load` hit this
  lower bound on all five workloads (§2.3): 4.167 % for four of them and
  6.644 % at Zipf 1.2, the last being `f_max/R = 19.93 % / 3`; load Gini is
  0.0000–0.0001 except 0.0757 at Zipf 1.2. For Zipf 1.2, `greedy-load`
  also keeps worst-drive bytes at 27.9 GiB while load-aware HRW piles cold
  blocks on access-light drives (42.2 ± 8.6 GiB).

### 1.9 `greedy-load` — centralised LPT

* This repo's `GreedyLoad`: hottest-first, each replica to the least-loaded
  eligible drive (no candidate restriction).
* **Theory:** Ronald L. Graham. "Bounds on Multiprocessing Timing Anomalies."
  SIAM Journal on Applied Mathematics 17(2):416–429, 1969.
  DOI [10.1137/0117039](https://doi.org/10.1137/0117039). LPT scheduling of
  independent jobs on m identical machines has makespan
  `≤ (4/3 − 1/(3m))·OPT`. There is no canonical code (standard scheduling
  greedy) and this bound does not directly cover replicated blocks, host
  diversity or access-share weights; it is cited as the origin of the
  heuristic, not as a guarantee for our setting.
* **Measured:** hits the hard lower bound on all five workloads (§2.3), but
  being centralised and history-free it moves 0.996/0.999 of blocks on
  single-drive add/remove and needs all frequencies.

### 1.10 `bounded-load-ring` — Consistent Hashing with Bounded Loads (CHBL)

* Vahab Mirrokni, Mikkel Thorup, Morteza Zadimoghaddam. "Consistent Hashing
  with Bounded Loads." SODA 2018, pp. 587–604.
  DOI [10.1137/1.9781611975031.39](https://doi.org/10.1137/1.9781611975031.39).
  arXiv: <https://arxiv.org/abs/1608.01350>. Google Research blog:
  <https://research.google/blog/consistent-hashing-with-bounded-loads/>.
* **Follow-up:** John Chen, Benjamin Coleman, Anshumali Shrivastava.
  "Revisiting Consistent Hashing with Bounded Loads." AAAI 2021,
  DOI [10.1609/aaai.v35i5.16517](https://doi.org/10.1609/aaai.v35i5.16517),
  arXiv: <https://arxiv.org/abs/1908.08762>. It identifies cascading-overflow
  pathologies in the original forwarding construction and proposes a
  minwise-hashing alternative; our module docstring/limitations mention this.
* **Original / reference implementation:** Google's production code is not
  public. Public reimplementations of the paper's forwarding algorithm
  include [`lafikl/consistent`](https://github.com/lafikl/consistent) and
  [`buraksezer/consistent`](https://github.com/buraksezer/consistent) (Go).
  Our `fshash/algorithms/bounded_ring.py` is our own implementation with
  deliberate extensions for this emulator: a **second byte budget**
  (`c × capacity-fair bytes`) in addition to the access-load cap, hottest-first
  offline insertion, host-aware replica walk, and a least-relative-overfill
  fallback when no drive satisfies both caps. These extensions mean the
  paper's load-only guarantee applies only when the access cap is feasible
  and the byte budget does not force a fallback.
* **Theory / numbers:**
  * max load `≤ ⌈c·m/n⌉` balls (`c = 1 + ε > 1`); for c = 1.02,
    N = 24 this is `1.02 × 4.1667 % = 4.250 %` of accesses.
  * movement: for ε ≤ 1, expected moved balls after a bin insert/remove is
    within `O(1/ε²)` of the optimum (`m/n`); for c ≥ 2 within
    `1 + O(log c / c)` of the optimum; ball insert/delete `O(1/ε²)`. At
    ε = 0.02 the worst-case factor is `O(2500)` — extremely loose, but it is
    the paper's bound.
  * the paper's introduction recalls that consistent hashing / random
    assignment (one choice) has max load `m/n + Θ(log n / log log n)` balls
    and uses forwarding to bound it.
* **Measured vs theory:** on uniform access our ring hits 4.25 ± 0.00 %
  (exactly the 4.250 % cap; worst-drive bytes 24.90 GiB = 1.02 × fair).
  With the dual budget and hottest-first fit, the cap can be exceeded under
  skew: 4.34 % at Zipf 0.7 and 4.57 % at Zipf 1.0. At Zipf 1.2 the cap is
  infeasible (`f_max/R = 6.644 % > 4.25 %`), and we measure 6.64 % — the
  hard lower bound, not the cap. Movement is 0.168/0.120 = 1.40× and
  0.181/0.125 = 1.45× the ideal, far below the `1/ε² = 2500` asymptotic
  bound.

### 1.11 `hot-set-rendezvous`

* This repo's `HotSetRendezvous`: cold blocks stay on plain HRW; only the
  hottest `hot_fraction = 5 %` are re-placed by the load-aware top-6 greedy
  rule. No paper introduces this exact hybrid, so there is no original
  implementation and no load theorem.
* **Related work:**
  * "PopRing: A Popularity-aware Replica Placement for Distributed Key-Value
    Store." CLOSER 2018.
    DOI [10.5220/0006703504400447](https://doi.org/10.5220/0006703504400447).
    A genetic-algorithm placement for skew; its abstract reports a 52 %
    load-imbalance reduction and 32 % replica-maintenance reduction while
    reconfiguring only ~6 % of data. Not directly comparable (different
    workload, objective and search method), but the same "reconfigure a
    small popular subset" motivation as our 5 % overlay.
  * "D-HASH: Dynamic Hot-key Aware Scalable Hashing for Load Balancing in
    Distributed Cache Systems." KSII Transactions on Internet and Information
    Systems, 2026. DOI
    [10.3837/tiis.2026.03.013](https://doi.org/10.3837/tiis.2026.03.013).
    Promotes only keys whose read count crosses a threshold to hot keys and
    spreads their reads over alternates; inspiration for the hot-set idea
    (our emulator is static and splits reads evenly across R replicas rather
    than adding dynamic alternates).
  * "HARC: Hotness-Aware Replicated Consistent Hashing for Load Balancing in
    Skewed and Dynamic Workloads." 2026. DOI
    [10.1109/ICCCBDA69573.2026.11676529](https://doi.org/10.1109/ICCCBDA69573.2026.11676529)
    (mentioned as further related work; not used).
* **What can be stated theoretically:** by construction at most
  `round(hot_fraction · n)` blocks can differ from plain HRW; in the
  topology experiment the overlay adds ~0.03 of blocks of movement over HRW
  (0.147/0.158 vs 0.112/0.124). Empirically it matches the lower bound on
  four of five workloads and gets 7.03 % at Zipf 1.2 while worst-drive bytes
  stay at 24.4–25.9 GiB.

### 1.12 Workload models

* **Zipf:** George Kingsley Zipf's rank-frequency law (1949) is the origin;
  the standard generator used here follows
  Jim Gray, Prakash Sundaresan, Susanne Englert, Kenneth Baclawski, Peter J.
  Weinberger. "Quickly Generating Billion-Record Synthetic Databases."
  SIGMOD 1994. DOI
  [10.1145/191843.191886](https://doi.org/10.1145/191843.191886).
  YCSB's generators:
  [`ZipfianGenerator.java`](https://github.com/brianfrankcooper/YCSB/blob/master/core/src/main/java/site/ycsb/generator/ZipfianGenerator.java)
  and
  [`ScrambledZipfianGenerator.java`](https://github.com/brianfrankcooper/YCSB/blob/master/core/src/main/java/site/ycsb/generator/ScrambledZipfianGenerator.java).
  Our `zipf` makes `p(rank r) ∝ r^-s` and scatters the ranks over the 50,000
  blocks with a random permutation; YCSB scrambles the key space with a
  hash instead. Both have the same sorted frequency multiset; our presets use
  s = 0.7, 1.0, 1.2, whereas YCSB's default `zipfian` is θ = 0.99.
* **YCSB benchmark:** Brian F. Cooper, Adam Silberstein, Erwin Tam, Raghu
  Ramakrishnan, Russell Sears. "Benchmarking Cloud Serving Systems with
  YCSB." SoCC 2010. DOI
  [10.1145/1807128.1807152](https://doi.org/10.1145/1807128.1807152).
  Repo: <https://github.com/brianfrankcooper/YCSB>.
* **`hotspot`:** YCSB
  [`HotspotIntegerGenerator.java`](https://github.com/brianfrankcooper/YCSB/blob/master/core/src/main/java/site/ycsb/generator/HotspotIntegerGenerator.java);
  defaults 20 % of keys get 80 % of operations, uniform inside the hot and
  cold sets — exactly our preset (`hot_fraction=0.2, hot_access=0.8`).
* **`uniform`:** no paper; every block equal.

## 2. Theory vs measured numbers

All numbers below are for the default emulator cluster: 24 drives on 6 hosts
(4 drives/host), R = 3, 50,000 equal-size blocks with access shares summing
to 1. "Replica-split" load splits a block's share equally among its 3
replicas; "primary" charges all of it to the first replica.

### 2.1 Uniform-access floors — random assignment / binomial model

If every primary assignment is an independent uniform draw among N = 24
drives, the per-drive number of primaries is `Binomial(50,000, 1/24)`
(mean 2083.3, sd 44.7, CV 2.15 %). Replica-split load behaves like 150,000
replica-slot draws; enforcing distinct hosts per block (3 distinct of 6
hosts, then a uniform drive in each host) reduces the variance slightly
(one block's replica of a given drive has probability 1/8, not 3/24
independently).

Monte Carlo (`theory_check.py`, 2,000 trials; the sd is across trials):

| quantity | model | E[max/avg] | E[busiest drive] |
|---|---|---|---|
| primary, 50k independent draws | Multinomial(50,000, 1/24) | 1.043 ± 0.010 | 4.347 % |
| replica-split, independent replica slots | Multinomial(150,000, 1/24) | 1.025 ± 0.006 | 4.269 % |
| replica-split, host-distinct replicas | block-level simulation | 1.024 ± 0.006 | 4.265 % |

Measured on the uniform workload (8 seeds):

| algorithm | primary max/avg | replica-split busiest % | reading |
|---|---|---|---|
| modulo | 1.0445 ± 0.0175 | 4.28 ± 0.03 | binomial floor |
| rendezvous | 1.0500 ± 0.0095 | 4.27 ± 0.02 | binomial floor (host-aware replica floor) |
| statistical-rush | 1.0484 ± 0.0129 | 4.27 ± 0.03 | binomial floor |
| crush | 1.0435 ± 0.0113 | 4.25 ± 0.03 | binomial floor |
| consistent-ring (T = 256) | 1.1380 ± 0.0178 | 4.47 ± 0.03 | above floor: token-arc variance (§2.2) |
| dynamo-balanced-ring (T = 256) | 1.0418 ± 0.0118 | 4.38 ± 0.03 | primary at floor; replica walk adds 1/√(Q/S) noise |

So for algorithms whose primary mapping is a uniform random function, the
measured primary and replica-split floors agree with the binomial prediction
within about one seed-sd. The balanced ring's primary layer is *at* the
primary floor (1.042 vs 1.043) at every T; its replica-split load is above
the floor at T = 256 (4.38 vs 4.27) and reaches 4.28 ± 0.03 at
Q/S = 2,048 in the token sweep.

### 2.2 Dynamo Strategy 1 primary arcs — `Beta(T, (N−1)T)`

For S1 with T random tokens per node, a node's arc share is
`Beta(T, (N−1)T)` with mean 1/N and `CV = sqrt((N−1)/(N·T+1)) ≈ 1/√T`.
The table shows the theoretical `E[primary max/avg]` (with the sd across
random token layouts in parentheses) against the measured values from
`results/dynamo_tokens.csv` (uniform access, 8 seeds; measured sd across
seeds reflects workload sampling only because the token layout is fixed by
the cluster's deterministic salts). S3's primary is compared with the
binomial floor of §2.1.

| T/drive | entries | theory E[S1 primary m/a] | S1 primary measured | S3 primary measured | S1 busiest % | S3 busiest % |
|---|---|---|---|---|---|---|
| 1 | 24 | 3.764 (± 0.986) | 3.286 ± 0.052 | 1.037 ± 0.009 | 7.81 ± 0.07 | 5.62 ± 0.04 |
| 2 | 48 | 2.806 (± 0.600) | 2.227 ± 0.024 | 1.044 ± 0.015 | 6.60 ± 0.08 | 6.97 ± 0.03 |
| 4 | 96 | 2.204 (± 0.378) | 1.829 ± 0.024 | 1.046 ± 0.013 | 8.08 ± 0.03 | 6.99 ± 0.04 |
| 8 | 192 | 1.806 (± 0.235) | 1.638 ± 0.023 | 1.045 ± 0.014 | 6.98 ± 0.07 | 5.25 ± 0.06 |
| 16 | 384 | 1.550 (± 0.160) | 1.553 ± 0.037 | 1.046 ± 0.006 | 5.92 ± 0.07 | 5.38 ± 0.03 |
| 32 | 768 | 1.374 (± 0.102) | 1.371 ± 0.025 | 1.050 ± 0.011 | 5.39 ± 0.05 | 4.83 ± 0.03 |
| 64 | 1,536 | 1.259 (± 0.069) | 1.242 ± 0.024 | 1.042 ± 0.010 | 4.91 ± 0.06 | 4.71 ± 0.03 |
| 128 | 3,072 | 1.180 (± 0.048) | 1.181 ± 0.017 | 1.043 ± 0.010 | 4.66 ± 0.04 | 4.47 ± 0.05 |
| 256 | 6,144 | 1.126 (± 0.031) | 1.138 ± 0.018 | 1.042 ± 0.012 | 4.47 ± 0.03 | 4.38 ± 0.03 |
| 512 | 12,288 | 1.089 (± 0.022) | 1.123 ± 0.012 | 1.042 ± 0.009 | 4.42 ± 0.03 | 4.37 ± 0.03 |
| 1,024 | 24,576 | 1.061 (± 0.016) | 1.071 ± 0.016 | 1.039 ± 0.008 | 4.38 ± 0.04 | 4.37 ± 0.02 |
| 2,048 | 49,152 | 1.043 (± 0.011) | 1.073 ± 0.009 | 1.038 ± 0.008 | 4.33 ± 0.06 | 4.28 ± 0.03 |
| 4,096 | 98,304 | 1.030 (± 0.008) | 1.054 ± 0.014 | 1.046 ± 0.009 | 4.32 ± 0.03 | 4.28 ± 0.03 |

Reading:

* The `Beta(T, (N−1)T)` prediction tracks S1 well for T ≥ 16 (within the
  seed sd / layout sd); for T ≤ 8 our single deterministic token layout is
  simply luckier than average (e.g. at T = 1, 3.286 vs 3.764 ± 0.986). It
  also exposes the limit of that formula: `Beta` describes arc *lengths*,
  not finite blocks, so at large T it should be combined with the
  50k-block binomial floor (1.043); measured 1.054 at T = 4,096 is
  consistent with that combination.
* S3's measured primary is flat at the binomial floor 1.043 at every T,
  as predicted by equal partitions.
* S3's replica-split busiest drive is *worse* than S1 at T = 1–4 because
  the replica-walk noise dominates (no closed form in Dynamo; measured
  5.62–6.99 % vs 6.60–8.08 %, non-monotone); from T = 8 onward S3 leads, and
  at T = 256 S3's 4.38 % matches S1 at T = 1,024 (4.38 %) — `~4×` fewer
  entries for the same replica-split balance in this setup. The paper's
  Figure 8 (30 nodes, N = 3) only claims the qualitative ordering and
  "three orders of magnitude less metadata" vs S1.

### 2.3 Hard lower bound for frequency-aware placement

For any placement with R replicas per block, the busiest drive's
replica-split share is at least

```
max( max_d load_d ) >= max( 1/N, f_max / R )
```

because the N drive shares sum to 1 (pigeonhole) and each of the R distinct
replicas of the hottest block receives `f_max / R`. This is derived in this
repo (not from a paper) and gives a per-workload target:

| workload | hottest block | lower bound busiest % | algorithms measured at the bound | best measured |
|---|---|---|---|---|
| uniform | 0.002 % | 4.167 % | adaptive HRW, load-aware, adaptive CRUSH, hot-set, greedy | 4.17 % |
| zipf-0.7 | 1.207 % | 4.167 % | load-aware, hot-set, greedy | 4.17 % |
| zipf-1.00 | 8.774 % | 4.167 % | load-aware, hot-set, greedy | 4.17 % |
| zipf-1.20 | 19.931 % | 6.644 % | load-aware, bounded-load ring, greedy | 6.64 % |
| hotspot | 0.008 % | 4.167 % | adaptive HRW, load-aware, adaptive CRUSH, hot-set, greedy | 4.17 % |

(bounded-load ring at Zipf 1.2 hits 6.64 % because the cap is infeasible
there; adaptive HRW and adaptive CRUSH at 9.03 % and 9.46 % are above the
bound, bounded-load ring 4.57 % and hot-set 7.03 % at Zipf 1.0/1.2 are the
interesting intermediate points.)

### 2.4 Movement theory vs measured

Baselines: ideal blocks moved = `R/(N+1) = 0.120` on add and `R/N = 0.125`
on remove; ideal replica slots moved per layer = `1/(N+1) = 0.040` on add,
`1/N = 0.0417` on remove. Measured ratios (`theory_check.py`, from
`results/topology_movement.csv`):

| algorithm | add blocks / ideal | remove blocks / ideal | add slots / (1/(N+1)) | remove slots / (1/N) |
|---|---|---|---|---|
| rendezvous | 0.93× | 0.99× | 1.68× | 1.80× |
| consistent-ring | 0.95× | 0.97× | 1.69× | 1.73× |
| dynamo-balanced-ring | 1.11× | 1.10× | 1.56× | 1.56× |
| statistical-rush | 2.00× | 2.22× | 2.52× | 2.85× |
| crush | 1.65× | 1.72× | 2.12× | 2.17× |
| adaptive-rendezvous | 1.25× | 1.20× | 2.66× | 2.48× |
| adaptive-crush | 2.14× | 2.00× | 2.85× | 2.58× |
| bounded-load-ring | 1.40× | 1.44× | 2.63× | 2.67× |
| hot-set-rendezvous | 1.22× | 1.26× | 2.44× | 2.50× |
| load-aware-rendezvous | 6.66× | 6.37× | 16.71× | 15.76× |
| greedy-load | 8.30× | 7.99× | 23.94× | 22.99× |

Comparison with the papers' numbers:

* **RUSH-T paper:** single-disk removal moves "about three times as many
  objects as optimal" in their system (6 sub-clusters × 4 disks, 10,000
  objects × 4 replicas); ours is 2.22× on remove and 2.00× on add. Same
  order of magnitude, different topology/replication.
* **CRUSH paper:** movement factor `m_actual/m_optimal` for straw buckets is
  near the optimal end, tree buckets ~25 % worse than plain RUSHT; ours is
  1.65×/1.72× blocks (or 2.1–2.2× per replica-slot lower bound) and moves
  17–22 % fewer blocks than RUSH-T.
* **CHBL paper:** for `c = 1 + ε` with ε ≤ 1, expected moves are within a
  factor `O(1/ε²)` of optimal after a bin insert/remove; at ε = 0.02 the
  bound's factor is 2,500 while the measured factor is 1.40×/1.45× (blocks)
  — far below the asymptotic worst case. The hard cap itself is tested in
  §1.10 / README (4.250 % cap vs 4.25 % measured at uniform).
* **Rendezvous / consistent ring:** the ideal lower bound is exactly
  achieved (0.93–0.99×, within workload/seed noise; the "remove" ideal is
  R/N while the ring's actual drive-level removal can be slightly below for
  host-aware placements).

## 3. Caveats when comparing theory and emulator

* **Frequency-aware methods are oracles.** Adaptive HRW/CRUSH, load-aware
  HRW, hot-set HRW and greedy LPT are fitted to the exact 50,000-block
  frequency vector; bounded-load ring uses it for hottest-first ordering.
  Theory for balanced allocations / CHBL assumes unit-weight balls or online
  arrival, not a static weighted population.
* **Replicas and hosts.** All algorithms enforce R replicas on distinct
  hosts; the CHBL/Beta theories above are single-choice/unit-ball models.
  The replica-split metric (each block's share split over R replicas) is our
  modelling choice; the 1/N, f_max/R lower bound and binomial floors are
  derived for that metric.
* **One deterministic token layout.** Token positions depend on drive ids
  (seeded salts), not on the workload seed. The eight workload seeds vary
  the block keys/frequencies, not the ring layout. So the measured sd for
  S1/S3 across seeds reflects block sampling, while the theory `±` is
  across random token layouts; at small T the two are different sources of
  variance and the measured mean can differ from the layout expectation by
  up to one layout sd.
* **Hash and workload differences.** SplitMix64 is not Murmur3 or Ceph's
  hash; our Zipf ranks are randomly permuted blocks, and hotspot loads are
  expected shares, not sampled traces.
  `README.md` documents deviations per algorithm (straw2 vs 2006 straw,
  rendezvous inside RUSH hosts, owner-table replay for Strategy 3, dual
  budget for bounded-load ring).
* **Dynamo's Figure 8 numbers are from a 30-node production system** with
  efficiency = mean/max and metadata in "abstract units"; our 24-drive
  emulator uses 8 seeds and measures replica-split busiest drive, so only
  the direction and relative metadata factor (4× vs their three orders of
  magnitude in a different configuration) are comparable.
