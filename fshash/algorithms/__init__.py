"""Placement algorithm registry."""

from __future__ import annotations

from .adaptive_crush import AdaptiveCrush
from .balanced_ring import DynamoBalancedRing
from .base import PlacementAlgorithm
from .bounded_ring import BoundedLoadRing
from .crush import CrushHash
from .greedy_load import GreedyLoad
from .hot_set import HotSetRendezvous
from .hrw import FrequencyAdaptiveRendezvous, RendezvousHash
from .load_aware import LoadAwareRendezvous
from .modulo import ModuloHash
from .ring import ConsistentHashRing
from .statistical import StatisticalHash

#: Short name -> class. Order is the default experiment order.
ALGORITHMS: dict[str, type[PlacementAlgorithm]] = {
    "modulo": ModuloHash,
    "consistent-ring": ConsistentHashRing,
    "dynamo-balanced-ring": DynamoBalancedRing,
    "rendezvous": RendezvousHash,
    "statistical-rush": StatisticalHash,
    "crush": CrushHash,
    "adaptive-rendezvous": FrequencyAdaptiveRendezvous,
    "load-aware-rendezvous": LoadAwareRendezvous,
    "bounded-load-ring": BoundedLoadRing,
    "adaptive-crush": AdaptiveCrush,
    "hot-set-rendezvous": HotSetRendezvous,
    "greedy-load": GreedyLoad,
}


def build(name: str, cluster, **kwargs) -> PlacementAlgorithm:
    """Instantiate a placement algorithm by registry name."""
    try:
        cls = ALGORITHMS[name]
    except KeyError as exc:
        raise KeyError(f"unknown algorithm {name!r}; available: {', '.join(ALGORITHMS)}") from exc
    return cls(cluster, **kwargs)


__all__ = [
    "ALGORITHMS",
    "PlacementAlgorithm",
    "ModuloHash",
    "ConsistentHashRing",
    "DynamoBalancedRing",
    "RendezvousHash",
    "StatisticalHash",
    "CrushHash",
    "FrequencyAdaptiveRendezvous",
    "LoadAwareRendezvous",
    "BoundedLoadRing",
    "AdaptiveCrush",
    "HotSetRendezvous",
    "GreedyLoad",
    "build",
]
