"""Monthly linear trend with a fixed binary64 accumulation order."""

import math
import numpy as np


def trend(values, weights):
    """Use the reference multiply-add order across BLAS implementations."""
    n = len(weights)
    if n == 1:
        return values[:, 0] * weights[0]
    out = values[:, 1] * weights[1]
    for j in (0, *range(2, n)):
        out = np.fromiter(
            (math.fma(x, weights[j], y) for x, y in zip(values[:, j], out)),
            dtype=float,
            count=len(values),
        )
    # Complete blocks use the vector kernel. The remaining rows accumulate in column order.
    remainder = len(values) % 4
    if remainder:
        tail = values[-remainder:]
        partial = tail[:, 0] * weights[0]
        for j in range(1, n):
            partial = np.array(
                [math.fma(x, weights[j], y) for x, y in zip(tail[:, j], partial)]
            )
        out[-remainder:] = partial
    return out
