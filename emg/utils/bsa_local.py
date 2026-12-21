"""
Pure-Python port of R `BaSAR::BaSAR.local` (BaSAR v1.3) for `nbackg = 0`.

`BaSAR.local(x, start, stop, nsamples, t, 0, window)` returns, for every sample
of `x`, a posterior over `nsamples` angular frequencies computed from a sliding
window of data. Model per window and frequency: [1, sin(wt), cos(wt)].

Two implementations with identical output:

- `bsa_local_reference`: direct per-window port, easy to compare with the R code.
- `bsa_local`: same maths, window sums taken from cumulative sums.

Quirks of the R code that are reproduced on purpose:

- `for (i in 1:n-1)` runs i = 0..n-1 (n rows, not n-1).
- Window is R indices [max(1, i-window), min(n, i+window)], so it is
  asymmetric and truncated at both ends (`ndata` varies per row).
- Time values inside a window are absolute, not reset to zero.
- `abs(factor < 1e-14)` in R is a boolean test, so factor < 1e-14 -> DBL_MIN.
- omega_k = 2pi/stop + k * (2pi/start - 2pi/stop) / nsamples, k = 1..nsamples.
"""
import numpy as np

NFUNC = 3  # [1, sin, cos]


def _omega_grid(start, stop, nsamples):
    start2 = 2 * np.pi / stop
    stop2 = 2 * np.pi / start
    return start2 + np.arange(1, nsamples + 1) * (stop2 - start2) / nsamples


def _window_bounds(n, window):
    """0-based half-open [lo, hi) slice for each of R's i = 0..n-1."""
    i = np.arange(n)
    lo = np.maximum(0, i - window - 1)
    hi = np.minimum(n, i + window)
    return lo, hi


def _finish(logst, omega, start, stop):
    """logST (n_rows, nsamples) -> normalised posterior and omega / (2 pi)."""
    nsamples = len(omega)
    maxlog = logst.max(axis=1, keepdims=True)
    # R: ST = 0 when maxlogST == 0
    p = np.where(maxlog != 0.0, np.exp(logst - maxlog), 0.0)
    dx = (omega.max() - omega.min()) / nsamples
    p = p / (p.sum(axis=1, keepdims=True) * dx)
    return p, omega / (2 * np.pi)


def _logst(sumh2, sumd2, ndata):
    """logST from projection energy `sumh2` and data energy `sumd2`."""
    factor = 1.0 - sumh2 / sumd2
    factor = np.where(factor < 1e-14, np.finfo(float).tiny, factor)
    return np.log(factor) * (NFUNC - ndata) / 2.0


def bsa_local_reference(data, t, start, stop, nsamples, window):
    """Direct port: one batched 3x3 solve per window. Returns (p, omega_hz)."""
    data = np.asarray(data, dtype=float)
    t = np.asarray(t, dtype=float)
    n = len(data)
    omega = _omega_grid(start, stop, nsamples)
    lo, hi = _window_bounds(n, window)
    logst = np.empty((n, nsamples))
    for r in range(n):
        d = data[lo[r]:hi[r]]
        tw = t[lo[r]:hi[r]]
        wt = tw[:, None] * omega[None, :]
        # design: (nsamples, ndata, 3)
        a = np.stack([np.ones((len(d), nsamples)), np.sin(wt), np.cos(wt)], -1)
        a = a.transpose(1, 0, 2)
        g = np.einsum('kni,knj->kij', a, a)
        b = np.einsum('kni,n->ki', a, d)
        sumh2 = np.einsum(
            'ki,ki->k', b, np.linalg.solve(g, b[..., None])[..., 0])
        logst[r] = _logst(sumh2, np.sum(d * d), len(d))
    return _finish(logst, omega, start, stop)


def bsa_local(data, t, start, stop, nsamples, window):
    """Fast version: window sums from cumulative sums. Returns (p, omega_hz)."""
    data = np.asarray(data, dtype=float)
    t = np.asarray(t, dtype=float)
    n = len(data)
    omega = _omega_grid(start, stop, nsamples)
    lo, hi = _window_bounds(n, window)

    wt = t[:, None] * omega[None, :]
    s, c = np.sin(wt), np.cos(wt)
    d = data[:, None]
    # Series whose window sums fill G (symmetric) and b; leading zero row so
    # that window sum = cs[hi] - cs[lo].
    series = np.stack([s, c, s * s, c * c, s * c, d * s, d * c], 0)
    cs = np.zeros((series.shape[0], n + 1, nsamples))
    np.cumsum(series, axis=1, out=cs[:, 1:])
    w = cs[:, hi] - cs[:, lo]  # (7, n, nsamples)
    ndata = (hi - lo).astype(float)[:, None]
    ones = np.broadcast_to(ndata, w[0].shape)
    ds = np.concatenate([[0.0], np.cumsum(data)])
    sumd = (ds[hi] - ds[lo])[:, None] * np.ones((1, nsamples))
    dd = np.concatenate([[0.0], np.cumsum(data * data)])
    sumd2 = (dd[hi] - dd[lo])[:, None]

    ss, cc, s2, c2, sc, ds_, dc = w
    # b' G^-1 b for symmetric 3x3 G = [[N,ss,cc],[ss,s2,sc],[cc,sc,c2]]
    # via the adjugate: avoids a batched linalg.solve.
    b0, b1, b2 = sumd, ds_, dc
    c00 = s2 * c2 - sc * sc
    c01 = cc * sc - ss * c2
    c02 = ss * sc - cc * s2
    c11 = ones * c2 - cc * cc
    c12 = cc * ss - ones * sc
    c22 = ones * s2 - ss * ss
    det = ones * c00 + ss * c01 + cc * c02
    quad = (c00 * b0 * b0 + c11 * b1 * b1 + c22 * b2 * b2
            + 2 * (c01 * b0 * b1 + c02 * b0 * b2 + c12 * b1 * b2))
    sumh2 = quad / det
    return _finish(_logst(sumh2, sumd2, ndata), omega, start, stop)
