"""Exact solvers: the optimal solution for small k (see README.md in this folder)."""

from rectapprox.solvers.exact.k1 import exact_k1, kadane_k1
from rectapprox.solvers.exact.k2 import exact_k2
from rectapprox.solvers.exact.k3 import exact_k3

__all__ = ["exact_k1", "exact_k2", "exact_k3", "kadane_k1"]
