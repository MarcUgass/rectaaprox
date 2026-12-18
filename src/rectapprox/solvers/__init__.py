"""Solvers: one folder per method of ``solve`` (see README.md in this folder)."""

from rectapprox.solvers.chords import chord_partition, chords
from rectapprox.solvers.guillotine import exact_k2, exact_k3, guillotine, guillotine_table, kadane_k1
from rectapprox.solvers.strips import strips

__all__ = ["chord_partition", "chords", "exact_k2", "exact_k3", "guillotine", "guillotine_table",
           "kadane_k1", "strips"]
