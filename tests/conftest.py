import numpy as np
import pytest

from fshash import generate_workload, make_cluster

HOST_AWARE = [
    "consistent-ring",
    "dynamo-balanced-ring",
    "rendezvous",
    "statistical-rush",
    "crush",
    "adaptive-rendezvous",
    "load-aware-rendezvous",
    "bounded-load-ring",
    "adaptive-crush",
    "hot-set-rendezvous",
    "greedy-load",
]


def hosts_of(placement, cluster):
    pos = np.searchsorted(cluster.ids, placement)
    return cluster.host_index[pos]


@pytest.fixture(scope="session")
def cluster():
    return make_cluster(24, drives_per_host=4, capacity=4 << 30)


@pytest.fixture(scope="session")
def workload():
    return generate_workload(20_000, skew=1.0, seed=7)


@pytest.fixture(scope="session")
def uniform_workload():
    return generate_workload(20_000, skew=0.0, seed=7)
