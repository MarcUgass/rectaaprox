"""Solvers: one folder per method of ``solve`` (see README.md in this folder)."""

from rectapprox.solvers.beam import beam_search
from rectapprox.solvers.exact import exact_k1, exact_k2, exact_k3, kadane_k1
from rectapprox.solvers.greedy import greedy_peel

__all__ = ["beam_search", "exact_k1", "exact_k2", "exact_k3", "greedy_peel", "kadane_k1"]
