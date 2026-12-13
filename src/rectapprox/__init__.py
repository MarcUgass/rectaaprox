"""rectapprox: approximate a rectilinear module with at most k disjoint rectangles.

Public API: ``solve`` (any k; ``k`` chosen from the shape if not given), ``choose_k``,
``k_zero`` (fewest rectangles for error 0), ``Rectangle``, ``evaluate`` (error of a solution),
``SummedAreaTable`` (score any rectangle in constant time) and shape checks.

This package must only depend on numpy and must never import from ``samplegen``,
``tests`` or ``experiments``.
"""

from rectapprox.error import ErrorReport, evaluate
from rectapprox.kzero import k_zero
from rectapprox.rectangle import Rectangle
from rectapprox.sat import SummedAreaTable
from rectapprox.solve import choose_k, solve
from rectapprox.shape import (
    bounding_box,
    has_holes,
    is_connected,
    is_simple_module,
    touches_all_borders,
)

__all__ = [
    "ErrorReport",
    "Rectangle",
    "SummedAreaTable",
    "choose_k",
    "evaluate",
    "k_zero",
    "solve",
    "bounding_box",
    "has_holes",
    "is_connected",
    "is_simple_module",
    "touches_all_borders",
]
__version__ = "0.1.0"
