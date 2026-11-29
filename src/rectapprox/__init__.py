"""rectapprox: approximate a rectilinear module with at most k disjoint rectangles.

Public API: ``solve`` (k = 1 and 2 for now), ``Rectangle``, ``evaluate`` (error of a solution),
``SummedAreaTable`` (score any rectangle in constant time) and shape checks.

This package must only depend on numpy and must never import from ``samplegen``,
``tests`` or ``experiments``.
"""

from rectapprox.error import ErrorReport, evaluate
from rectapprox.rectangle import Rectangle
from rectapprox.sat import SummedAreaTable
from rectapprox.solve import solve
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
    "evaluate",
    "solve",
    "bounding_box",
    "has_holes",
    "is_connected",
    "is_simple_module",
    "touches_all_borders",
]
__version__ = "0.1.0"
