"""Axis-aligned rectangle on a matrix grid, using Python-style half-open bounds."""

from dataclasses import dataclass

import numpy as np


def _is_int(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


@dataclass(frozen=True)
class Rectangle:
    """Rectangle covering rows ``r1..r2-1`` and columns ``c1..c2-1``.

    Bounds follow Python slicing (end excluded), so ``M[rect.slices]`` is exactly
    the part of ``M`` covered by the rectangle. Row 0 is the top row.
    The object is immutable and hashable (it can be stored in sets).
    """

    r1: int
    r2: int
    c1: int
    c2: int

    def __post_init__(self):
        if not all(_is_int(v) for v in (self.r1, self.r2, self.c1, self.c2)):
            raise TypeError(f"Rectangle bounds must be integers: {self}")
        if not (0 <= self.r1 < self.r2 and 0 <= self.c1 < self.c2):
            raise ValueError(
                f"Invalid rectangle {self}: need 0 <= r1 < r2 and 0 <= c1 < c2"
            )

    @property
    def height(self) -> int:
        """Number of rows."""
        return self.r2 - self.r1

    @property
    def width(self) -> int:
        """Number of columns."""
        return self.c2 - self.c1

    @property
    def n_cells(self) -> int:
        """Number of cells covered."""
        return self.height * self.width

    @property
    def slices(self) -> tuple[slice, slice]:
        """Row and column slices, to use as ``M[rect.slices]``."""
        return slice(self.r1, self.r2), slice(self.c1, self.c2)

    def transposed(self) -> "Rectangle":
        """The same rectangle in the transposed matrix (rows and columns swapped)."""
        return Rectangle(self.c1, self.c2, self.r1, self.r2)

    def overlaps(self, other: "Rectangle") -> bool:
        """True if both rectangles share at least one cell."""
        return (
            max(self.r1, other.r1) < min(self.r2, other.r2)
            and max(self.c1, other.c1) < min(self.c2, other.c2)
        )

    def touches(self, other: "Rectangle") -> bool:
        """True if both rectangles share part of a side without overlapping.

        Touching only at a corner does not count: the union would not be a
        single 4-connected piece.
        """
        rows_shared = max(self.r1, other.r1) < min(self.r2, other.r2)
        cols_shared = max(self.c1, other.c1) < min(self.c2, other.c2)
        side_by_side = (self.c2 == other.c1 or other.c2 == self.c1) and rows_shared
        stacked = (self.r2 == other.r1 or other.r2 == self.r1) and cols_shared
        return side_by_side or stacked

    def paint(self, matrix: np.ndarray, value=1) -> None:
        """Set the rectangle's cells of ``matrix`` to ``value`` (in place).

        Raises ``ValueError`` if the rectangle does not fit inside the matrix
        (numpy would otherwise silently clip it).
        """
        n_rows, n_cols = matrix.shape
        if self.r2 > n_rows or self.c2 > n_cols:
            raise ValueError(
                f"{self} does not fit in a {n_rows}x{n_cols} matrix"
            )
        matrix[self.slices] = value
