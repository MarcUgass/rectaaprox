"""Solvers built on straight (guillotine) cuts: exact for k <= 3, best guillotine solution
for k >= 4 (see README.md in this folder)."""

from rectapprox.solvers.guillotine.dp import guillotine_table
from rectapprox.solvers.guillotine.k1 import kadane_k1
from rectapprox.solvers.guillotine.k2 import exact_k2
from rectapprox.solvers.guillotine.k3 import exact_k3
from rectapprox.solvers.guillotine.solver import EXACT_UP_TO, guillotine

__all__ = ["EXACT_UP_TO", "exact_k2", "exact_k3", "guillotine", "guillotine_table", "kadane_k1"]
