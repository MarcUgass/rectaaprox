"""Chord partition: cut the shape into its fewest rectangles, then keep at most k
(see README.md in this folder)."""

from rectapprox.solvers.chords.partition import chord_partition
from rectapprox.solvers.chords.solver import chords

__all__ = ["chord_partition", "chords"]
