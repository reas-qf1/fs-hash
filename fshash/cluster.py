"""Cluster description: drives, capacities, weights and failure domains."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class Drive:
    """One storage drive (an OSD / disk) in the emulated cluster.

    id       stable identifier; placement results refer to drives by id, not by
             list position, so that adding/removing drives does not silently
             change the meaning of existing placements.
    capacity nominal size in bytes (used for the capacity-balance metric).
    weight   relative placement weight; None means "proportional to capacity".
    host     failure domain used for replica placement (replicas must land on
             different hosts).
    rack     coarser failure domain, kept for future rack-aware rules.
    """

    id: int
    capacity: int
    weight: float | None = None
    host: str = "host-0"
    rack: str = "rack-0"


class Cluster:
    """An immutable snapshot of the drive set and its topology."""

    def __init__(self, drives: Sequence[Drive]):
        if not drives:
            raise ValueError("cluster needs at least one drive")
        ordered = tuple(sorted(drives, key=lambda d: d.id))
        ids = [d.id for d in ordered]
        if len(set(ids)) != len(ids):
            raise ValueError("drive ids must be unique")
        for d in ordered:
            if d.capacity <= 0:
                raise ValueError(f"drive {d.id}: capacity must be positive")
            if d.weight is not None and d.weight <= 0:
                raise ValueError(f"drive {d.id}: weight must be positive")

        self.drives: tuple[Drive, ...] = ordered
        self.ids = np.array(ids, dtype=np.int64)
        self.id_to_pos = {d.id: i for i, d in enumerate(ordered)}
        self.index = self.ids  # alias: drive id at each position
        self.capacities = np.array([float(d.capacity) for d in ordered], dtype=np.float64)
        self.weights = np.array(
            [float(d.capacity if d.weight is None else d.weight) for d in ordered],
            dtype=np.float64,
        )
        self.total_capacity = float(self.capacities.sum())
        self.total_weight = float(self.weights.sum())

        # Failure domains: hosts are ordered by first appearance in drive order,
        # so adding a drive to an existing host never renumbers other hosts, and
        # a brand new host is appended at the end.
        host_order: dict[str, int] = {}
        for d in ordered:
            host_order.setdefault(d.host, len(host_order))
        self.host_names: tuple[str, ...] = tuple(host_order)
        self.host_index = np.array([host_order[d.host] for d in ordered], dtype=np.int64)
        self.n_hosts = len(host_order)

    # -- convenience -------------------------------------------------------
    @property
    def n_drives(self) -> int:
        return len(self.drives)

    def positions(self, drive_ids) -> np.ndarray:
        """Map drive ids -> positions in this cluster."""
        out = np.empty(np.shape(drive_ids), dtype=np.int64)
        flat = np.asarray(drive_ids).ravel()
        for i, did in enumerate(flat):
            try:
                out.ravel()[i] = self.id_to_pos[int(did)]
            except KeyError as exc:
                raise KeyError(f"drive id {did} is not part of this cluster") from exc
        return out

    def to_ids(self, positions) -> np.ndarray:
        return self.ids[np.asarray(positions, dtype=np.int64)]

    def host_weights(self) -> np.ndarray:
        """Total weight of each host."""
        return np.bincount(self.host_index, weights=self.weights, minlength=self.n_hosts)

    def host_members(self) -> list[np.ndarray]:
        return [np.flatnonzero(self.host_index == h) for h in range(self.n_hosts)]

    # -- topology changes --------------------------------------------------
    def add_drive(self, drive: Drive) -> "Cluster":
        if drive.id in self.id_to_pos:
            raise ValueError(f"drive id {drive.id} already exists")
        return Cluster((*self.drives, drive))

    def remove_drive(self, drive_id: int) -> "Cluster":
        if drive_id not in self.id_to_pos:
            raise KeyError(f"drive id {drive_id} does not exist")
        return Cluster(tuple(d for d in self.drives if d.id != drive_id))

    def replace(self, drives: Iterable[Drive]) -> "Cluster":
        return Cluster(tuple(drives))

    def __len__(self) -> int:
        return len(self.drives)

    def __repr__(self) -> str:
        return (
            f"Cluster(n_drives={self.n_drives}, n_hosts={self.n_hosts}, "
            f"total_capacity={self.total_capacity:.3g})"
        )


def make_cluster(
    n_drives: int = 24,
    drives_per_host: int = 4,
    capacity: int = 4 << 30,
    capacities: Sequence[int] | None = None,
    weights: Sequence[float] | None = None,
    host_prefix: str = "host",
) -> Cluster:
    """Build a regular cluster: hosts of `drives_per_host` drives each.

    Drive ids are 0..n_drives-1. Racks are assigned two hosts per rack.
    """
    if n_drives <= 0:
        raise ValueError("n_drives must be positive")
    if drives_per_host <= 0:
        raise ValueError("drives_per_host must be positive")
    drives = []
    for i in range(n_drives):
        host_idx = i // drives_per_host
        rack_idx = host_idx // 2
        drives.append(
            Drive(
                id=i,
                capacity=int(capacities[i]) if capacities is not None else int(capacity),
                weight=float(weights[i]) if weights is not None else None,
                host=f"{host_prefix}-{host_idx}",
                rack=f"rack-{rack_idx}",
            )
        )
    return Cluster(drives)
