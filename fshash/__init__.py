"""fs-hash: an emulator for block-placement (hashing) algorithms in distributed
file systems, with a focus on access-frequency-aware load distribution.
"""

from .cluster import Cluster, Drive, make_cluster
from .emulator import (
    RunResult,
    grown_cluster,
    movement_table,
    run_algorithm,
    run_algorithms,
    shrunk_cluster,
    summary_table,
    topology_experiment,
)
from .metrics import balance_stats, gini, movement, placement_metrics
from .workload import (
    WORKLOAD_PRESETS,
    Workload,
    generate_preset,
    generate_workload,
    hotspot_freqs,
    uniform_freqs,
    zipf_freqs,
)

__all__ = [
    "Cluster",
    "Drive",
    "make_cluster",
    "RunResult",
    "grown_cluster",
    "shrunk_cluster",
    "run_algorithm",
    "run_algorithms",
    "topology_experiment",
    "summary_table",
    "movement_table",
    "balance_stats",
    "gini",
    "movement",
    "placement_metrics",
    "Workload",
    "WORKLOAD_PRESETS",
    "generate_workload",
    "generate_preset",
    "uniform_freqs",
    "zipf_freqs",
    "hotspot_freqs",
]
