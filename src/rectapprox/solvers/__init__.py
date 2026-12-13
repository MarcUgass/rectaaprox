"""Solvers: one folder per method of ``solve`` (see README.md in this folder)."""

from rectapprox.solvers.beam import beam_search
from rectapprox.solvers.chords import chord_partition, chords
from rectapprox.solvers.guillotine import (exact, exact_k1, exact_k2, exact_k3, guillotine,
                                           guillotine_table, kadane_k1)
from rectapprox.solvers.strips import strips

__all__ = ["beam_search", "chord_partition", "chords", "exact", "exact_k1", "exact_k2", "exact_k3", "guillotine",
           "guillotine_table", "kadane_k1", "strips"]
