"""Frozen native-coordinate, native-flux rendering; no class/redshift overlays."""
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks
from .rendering import _runs

POLICY = 'native_flux_sigma12_margin02_no_markers_v1'
SIGMA = 1.2


def segments(wave, valid):
    step = np.median(np.diff(wave))
    for lo, hi in _runs(valid):
        edges = [lo] + list(lo + 1 + np.flatnonzero(np.diff(wave[lo:hi]) > 2.5 * step)) + [hi]
        yield from zip(edges[:-1], edges[1:])


def prepare(wave, flux, ivar, mask=None):
    w, f, v = [np.asarray(a, dtype=float).copy() for a in (wave, flux, ivar)]
    if not (w.ndim == 1 and w.shape == f.shape == v.shape and np.all(np.diff(w) > 0)):
        raise ValueError('Native arrays must have identical shapes and increasing wavelengths')
    valid = np.isfinite(w) & np.isfinite(f) & np.isfinite(v) & (v > 0)
    if mask is not None:
        valid &= np.asarray(mask) == 0
    if valid.sum() < 100:
        raise ValueError('Fewer than 100 valid native pixels')
    y = np.full(len(w), np.nan)
    for lo, hi in segments(w, valid):
        a, b = w[lo:hi], f[lo:hi]
        # On native, possibly logarithmic coordinates, compute the kernel using
        # actual wavelength separations. Vectorized shifts never cross gaps.
        radius = min(hi-lo-1, int(np.ceil(4*SIGMA / np.min(np.diff(a)))) if hi-lo > 1 else 0)
        total, weight = b.copy(), np.ones(len(a))
        for shift in range(1, radius+1):
            d = a[shift:] - a[:-shift]
            k = np.exp(-.5*(d/SIGMA)**2) * (d <= 4*SIGMA + 1e-8)
            total[shift:] += k*b[:-shift]; weight[shift:] += k
            total[:-shift] += k*b[shift:]; weight[:-shift] += k
        y[lo:hi] = total / weight
    return {'wave': w, 'flux': f, 'ivar': v, 'valid': valid, 'smooth': y}


def bounds(arr):
    w, f, v, good, y = [arr[k] for k in ('wave', 'flux', 'ivar', 'valid', 'smooth')]
    runs = list(segments(w, good))
    axis = np.zeros(len(w), bool)
    for lo, hi in runs:
        if hi-lo >= 3: axis[lo:hi] = True
    if not axis.any(): raise ValueError('No contiguous samples for display')
    low, high = map(float, np.quantile(y[axis], [.001, .999]))
    pad = .1*(high-low); base = (low-pad, high+pad); protected = []
    for lo, hi in runs:
        if hi-lo < 3: continue
        for sign in (-1, 1):
            for p in find_peaks(sign*y[lo:hi])[0]:
                i = lo+int(p)
                if base[0] <= y[i] <= base[1]: continue
                left, right = np.searchsorted(w, [w[i]-40, w[i]+40])
                ix = np.arange(left, right); ix = ix[good[ix] & (ix != i)]
                if len(ix) < 20: continue
                background = np.median(y[ix]); amp = sign*(y[i]-background)
                if amp <= 0: continue
                a, b = i, i
                while a > lo and sign*(y[a-1]-background) >= amp*.5: a -= 1
                while b+1 < hi and sign*(y[b+1]-background) >= amp*.5: b += 1
                width = w[b]-w[a]+np.median(np.diff(w[lo:hi]))
                interior = min(w[i]-w[lo], w[hi-1]-w[i]) >= 4.8-1e-8
                ratio = v[i]/np.median(v[ix])
                snr = abs(f[i]-np.median(f[ix]))*np.sqrt(v[i])
                if snr >= 5 and ((ratio >= .1 and interior) or width >= 6.4-1e-8):
                    low, high = min(low, float(y[i])), max(high, float(y[i]))
                    protected.append(float(w[i]))
    pad = .1*(high-low)
    if pad <= 0: pad = max(abs(low)*.01, 1e-8)
    return [low-pad, high+pad], protected


def render(arr, path, survey='DESI', ylim=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator
    limits, protected = bounds(arr)
    if ylim is not None: limits = list(ylim)
    w, y, good = [arr[k] for k in ('wave', 'smooth', 'valid')]
    lo, hi = w[good][[0, -1]]; margin = .02*(hi-lo)
    fig, ax = plt.subplots(figsize=(12, 4), dpi=128)
    fig.subplots_adjust(left=.085, right=.99, bottom=.15, top=.95)
    for a, b in segments(w, good): ax.plot(w[a:b], y[a:b], lw=.8, color='#175ea8')
    ylabel = 'Relative flux' if survey == 'LAMOST' else r'Flux [$10^{-17}$ erg s$^{-1}$ cm$^{-2}$ $\AA^{-1}$]'
    ax.set(xlim=(lo-margin, hi+margin), ylim=limits,
           xlabel='Observed wavelength [Angstrom]', ylabel=ylabel)
    ax.xaxis.set_major_locator(MultipleLocator(500)); ax.xaxis.set_minor_locator(MultipleLocator(100))
    ax.grid(alpha=.15)
    assert not ax.collections and not ax.texts
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=128, pil_kwargs={'compress_level': 1}); plt.close(fig)
    return {'render_policy': POLICY, 'native_pixels': len(w), 'valid_pixels': int(good.sum()),
            'wavelength_range': [float(lo), float(hi)], 'ylim': limits,
            'protected_peaks': protected, 'sigma_angstrom': SIGMA, 'x_margin_fraction': .02,
            'resampled': False, 'standardized': False, 'markers': False,
            'smoothed_outside_display': int(np.sum(good & ((y < limits[0]) | (y > limits[1]))))}


def read_fits(path, survey, apply_mask=True):
    from astropy.io import fits
    with fits.open(path, memmap=False) as hdus:
        d = hdus[1].data
        if survey == 'SDSS':
            w, f, v = 10.**np.asarray(d['LOGLAM'], float), d['FLUX'], d['IVAR']
            mask = d['AND_MASK']
        else:
            w, f, v = d['WAVELENGTH'][0], d['FLUX'][0], d['IVAR'][0]
            mask = d['ANDMASK'][0]
        return prepare(w, f, v, mask if apply_mask else None)
