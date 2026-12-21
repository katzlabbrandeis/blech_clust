"""Port of BaSAR.local must match R output (fixture) and the reference port."""
import os
import numpy as np
from emg.utils.bsa_local import bsa_local, bsa_local_reference

FIX = os.path.join(os.path.dirname(__file__),
                   'data', 'bsa_local_r_fixture.npz')


def test_matches_r_fixture():
    f = np.load(FIX)
    for fn in (bsa_local, bsa_local_reference):
        p, omega = fn(f['x'], f['t'], 0.1, 1, 20, 300)
        assert p.shape == f['p'].shape
        np.testing.assert_allclose(omega, f['omega'], rtol=1e-12)
        np.testing.assert_allclose(
            p, f['p'], rtol=1e-6, atol=1e-8 * f['p'].max())


def test_fast_matches_reference_short_window():
    rng = np.random.default_rng(0)
    t = (np.arange(200) + 1) / 1000.0
    x = np.abs(3 + rng.normal(size=200))
    p1, _ = bsa_local(x, t, 0.1, 1, 20, 40)
    p2, _ = bsa_local_reference(x, t, 0.1, 1, 20, 40)
    np.testing.assert_allclose(p1, p2, rtol=1e-6, atol=1e-8 * p2.max())
