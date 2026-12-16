"""Gauss–Newton solve for time-local vector residuals on a 50 Hz grid."""

import numpy as np
from scipy.linalg import solveh_banded

from .dynamics import D


class Normal:
    def __init__(self, n):
        self.n = n
        self.blocks = [np.zeros((n - i, D, D)) for i in range(4)]
        self.g = np.zeros((n, D))
        self.costs = {}
        self.maxima = {}

    def record(self, key, e, w):
        self.costs[key] = self.costs.get(key, 0) + np.sum((e * w) ** 2) / self.n
        self.maxima[key] = max(self.maxima.get(key, 0), np.max(np.abs(e) * (np.array(w) != 0), initial=0))

    def add(self, key, e, J, w=1.0, base=0):
        """Per-frame residuals with a (frame, row, variable) Jacobian."""
        if e.ndim == 1:
            e, J = e[:, None], J[:, None, :]
        self.record(key, e, w)
        sl = slice(base, base + J.shape[-1])
        Jw = J * np.broadcast_to(w, e.shape)[:, :, None]
        jt = Jw.swapaxes(1, 2)
        self.blocks[0][:, sl, sl] += jt @ Jw
        self.g[:, sl] += (jt @ (e * w)[:, :, None])[:, :, 0]

    def local(self, key, e, jac):
        """A residual per frame, touching previous, current and next variables."""
        self.record(key, e, 1.0)
        left, center, right = jac
        center[0] += left[0]
        center[-1] += right[-1]
        js = [(0, left[1:]), (1, center), (2, right[:-1])]
        for i, J in js:
            start = max(0, i - 1)
            m = len(J)
            s = slice(start, start + m)
            JT = J.swapaxes(1, 2)
            self.g[s] += (JT @ e[max(0, 1 - i) : max(0, 1 - i) + m, :, None])[:, :, 0]
            self.blocks[0][s] += JT @ J
        self.blocks[1] += center[1:].swapaxes(1, 2) @ left[1:] + right[:-1].swapaxes(1, 2) @ center[:-1]
        self.blocks[2] += right[1:-1].swapaxes(1, 2) @ left[1:-1]

    def diag(self, key, e, w, base=0, coeffs=(1,)):
        """Separable channels and their temporal finite differences."""
        self.record(key, e, w)
        center = np.asarray(coeffs)
        k = np.arange(e.shape[1]) + base
        m = len(e)
        for i, x in enumerate(center):
            self.g[i : i + m, k] += x * e * w * w
            for j, y in enumerate(center[: i + 1]):
                self.blocks[i - j][j : j + m, k, k] += x * y * w * w

    def solve(self, damp):
        k = np.arange(D)
        self.blocks[0][:, k, k] += damp * damp + 1e-7
        # LAPACK lower triangular band storage. The temporal stencil has radius 3.
        ab = np.zeros((self.n * D, 4 * D), order="C")
        for offset, H in enumerate(self.blocks):
            m = len(H)
            cols = ab[: m * D].reshape(m, D, -1)
            for j in range(D):
                start = D * offset - j
                if start < 0:
                    cols[:, j, : D + start] = H[:, -start:, j]
                else:
                    cols[:, j, start : start + D] = H[:, :, j]
        return solveh_banded(
            ab.T, -self.g.ravel(), lower=True, overwrite_ab=True, overwrite_b=True, check_finite=True
        ).reshape(self.n, D)
