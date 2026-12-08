"""Conservative, label-independent repair of negligible-weight extreme pixels.

This is an explicit opt-in policy; historical rendering stays reproducible.
No interpolation, flux clipping, or expansion to adjacent pixels is performed.
"""
import numpy as np

POLICY = 'negligible_weight_extreme_v1'


def mask_negligible_extremes(flux, ivar):
    f, v = np.asarray(flux, float), np.asarray(ivar, float)
    valid = np.isfinite(f) & np.isfinite(v) & (v > 0)
    out = v.copy()
    changes = []
    if valid.sum() < 100:
        return out, changes
    # A million times less information than a typical valid pixel is only
    # a candidate. Also demand an extreme local residual, not just low S/N.
    candidates = np.flatnonzero(valid & (v < np.median(v[valid]) * 1e-6))
    for i in candidates:
        ix = np.arange(max(0, i - 50), min(len(f), i + 51))
        ix = ix[(ix != i) & valid[ix]]
        if len(ix) < 30:
            continue
        med_v = np.median(v[ix])
        med_f = np.median(f[ix])
        scale = max(1.4826 * np.median(np.abs(f[ix] - med_f)),
                    1 / np.sqrt(med_v), 1e-12)
        ratio = v[i] / med_v
        residual = abs(f[i] - med_f) / scale
        if ratio < 1e-6 and residual > 20:
            changes.append(dict(pixel=int(i), flux=float(f[i]), ivar=float(v[i]),
                                local_ivar_ratio=float(ratio), local_residual_scale=float(residual)))
            out[i] = 0
    return out, changes
