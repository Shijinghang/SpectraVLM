"""Numerical adapters must not invent coverage or bridge invalid measurements."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from prepare_table2_spectra import resample_astro, WAVE


def test_native_desi_grid_is_not_changed_or_smoothed():
    flux = np.sin(WAVE/3)
    ivar = np.ones_like(flux)
    ivar[17] = 0
    output = resample_astro(WAVE, flux, ivar)
    np.testing.assert_array_equal(output, np.where(ivar > 0, flux, 0).astype('float32'))


def test_no_extrapolation_and_linear_adjacent_interpolation():
    wave = np.array([4000., 4002., 4004.])
    output = resample_astro(wave, 2*wave, np.ones(3))
    good = (WAVE >= 4000) & (WAVE <= 4004)
    np.testing.assert_allclose(output[good], 2*WAVE[good], rtol=1e-6)
    assert not output[~good].any()


def test_invalid_pixel_gap_is_not_bridged():
    wave = np.array([4000., 4002., 4004., 4006., 4008.])
    output = resample_astro(wave, np.ones(5), np.array([1., 1., 0., 1., 1.]))
    gap = (WAVE > 4002) & (WAVE < 4006)
    assert not output[gap].any()


def test_large_wavelength_gap_is_not_bridged():
    wave = np.array([4000., 4001., 4002., 4500., 4501.])
    output = resample_astro(wave, np.ones(5), np.ones(5))
    assert not output[(WAVE > 4002) & (WAVE < 4500)].any()
