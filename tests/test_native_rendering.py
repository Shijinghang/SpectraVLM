import numpy as np
from spectral_llm.data.native_rendering import prepare, bounds


def test_native_log_grid_and_flux_preserved():
    w = np.exp(np.linspace(np.log(3700), np.log(9000), 3901))
    f = np.ones(len(w))*17.3
    result = prepare(w, f, np.ones(len(w)))
    np.testing.assert_array_equal(result['wave'], w)
    np.testing.assert_array_equal(result['flux'], f)
    np.testing.assert_allclose(result['smooth'], f, atol=1e-12)


def test_masked_discontinuity_does_not_leak():
    w = 3600 + .8*np.arange(300)
    f = np.r_[np.zeros(150), np.ones(150)*100]
    mask = np.zeros(300, int); mask[148:152] = 1
    result = prepare(w, f, np.ones(300), mask)
    np.testing.assert_allclose(result['smooth'][:148], 0)
    np.testing.assert_allclose(result['smooth'][152:], 100)
    assert np.isnan(result['smooth'][148:152]).all()


def test_wavelength_gap_does_not_blend():
    w = np.r_[3600+.8*np.arange(150), 4000+.8*np.arange(150)]
    f = np.r_[np.zeros(150), np.ones(150)*10]
    result = prepare(w, f, np.ones(300))
    np.testing.assert_allclose(result['smooth'], f, atol=1e-12)


def test_bounds_do_not_modify_curves():
    w = 3600+.8*np.arange(1000)
    f = np.sin(w/30); f[500] = 1000
    iv = np.ones(1000); iv[500] = 1e-10
    result = prepare(w, f, iv); before = result['smooth'].copy()
    lim, _ = bounds(result)
    np.testing.assert_array_equal(result['smooth'], before)
    assert lim[1] < np.max(result['smooth'])
