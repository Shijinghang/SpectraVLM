import io,pickle,sys
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

WAVE=3600.0+0.8*np.arange(7781)
SMOOTH_SIGMA_PIXELS=1.5
DEFAULT_X_MARGIN=0.02
LEGACY_RENDER_POLICY='native_coverage_margin02_v1'
LEGACY_DISPLAY_POLICY='full_extrema_v1'
DISPLAY_POLICY='smoothed_quantiles_supported_peaks_v2'
RENDER_POLICY='native_margin02_supported_peaks_v2'

def _ensure_numpy_core_compat() -> None:
    """Install numpy._core compatibility aliases in sys.modules if missing."""
    import numpy as _np

    try:
        import numpy.core as _np_core
    except Exception:
        _np_core = _np
    sys.modules.setdefault('numpy._core', _np_core)

    submods = {
        'multiarray': 'numpy.core.multiarray',
        'numeric': 'numpy.core.numeric',
        'umath': 'numpy.core.umath',
        'fromnumeric': 'numpy.core.fromnumeric',
        'arrayprint': 'numpy.core.arrayprint',
        'function_base': 'numpy.core.function_base',
        'defchararray': 'numpy.core.defchararray',
    }
    for name, target in submods.items():
        try:
            module = __import__(target, fromlist=['*'])
        except Exception:
            module = _np_core if hasattr(_np_core, name) else _np
        sys.modules.setdefault(f'numpy._core.{name}', module)

    core_mod = sys.modules['numpy._core']
    if not hasattr(core_mod, '_frombuffer'):
        setattr(core_mod, '_frombuffer', _np.frombuffer)
    if not hasattr(core_mod, 'fromstring'):
        setattr(core_mod, 'fromstring', _np.fromstring)
    if not hasattr(core_mod, 'fromfile'):
        setattr(core_mod, 'fromfile', _np.fromfile)

def _safe_pickle_loads(data: bytes):
    """Load pickled samples across NumPy versions that renamed private modules."""
    import numpy as _np

    class _NumpyCompatUnpickler(pickle.Unpickler):

        def find_class(self, module, name):
            if module.startswith('numpy._core'):
                if name == '_frombuffer':
                    return _np.frombuffer
                if name == 'fromstring':
                    return _np.fromstring
                if name == 'fromfile':
                    return _np.fromfile
                try:
                    return getattr(_np, name)
                except AttributeError:
                    try:
                        return getattr(_np.core, name)
                    except AttributeError:
                        return super().find_class('numpy', name)
            if module in ('numpy.core', 'numpy'):
                try:
                    return getattr(_np, name)
                except AttributeError:
                    return super().find_class('numpy', name)
            return super().find_class(module, name)

    try:
        return pickle.loads(data)
    except Exception as e:
        msg = str(e)
        if 'numpy._core' in msg or '_frombuffer' in msg or 'No module named' in msg:
            _ensure_numpy_core_compat()
            try:
                return pickle.loads(data)
            except Exception:
                buf = io.BytesIO(data)
                return _NumpyCompatUnpickler(buf).load()
        raise

def _runs(mask):
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))

def prepare_spectrum(flux, ivar):
    """Use shape-compatible affine normalization; do not bridge masked gaps.

    The returned arrays use NaN at invalid pixels, including the smoothed curve.
    Each valid run is smoothed independently with a 1.5-pixel (1.2 A) Gaussian.
    The flux-only student may include pixels excluded here using inverse variance;
    offsets/scales need not be numerically identical. Do not supervise mask-only
    gaps or exact quality/uncertainty values from these teacher-side checks.
    Metadata records display conventions; array NaNs must not be JSON serialized.
    """
    flux, ivar = np.asarray(flux, float), np.asarray(ivar, float)
    if flux.shape != WAVE.shape or ivar.shape != WAVE.shape:
        raise ValueError("Expected 7781 flux and inverse-variance samples")
    valid = np.isfinite(flux) & np.isfinite(ivar) & (ivar > 0)
    if valid.sum() < 100:
        raise ValueError("Too few usable spectrum pixels")
    offset, scale = float(np.mean(flux[valid])), float(np.std(flux[valid]))
    # A truly constant spectrum has no shape to normalize. Do not divide by zero.
    if not np.isfinite(scale) or scale <= np.finfo(float).tiny:
        scale = 1.0
    y = np.full(flux.shape, np.nan)
    error = np.full(flux.shape, np.nan)
    y[valid] = (flux[valid] - offset) / scale
    error[valid] = 1.0 / np.sqrt(ivar[valid]) / scale
    smooth = np.full(flux.shape, np.nan)
    for start, stop in _runs(valid):
        smooth[start:stop] = gaussian_filter1d(
            y[start:stop], SMOOTH_SIGMA_PIXELS, mode="nearest", truncate=4.0
        )
    return {
        "wave": WAVE.copy(), "flux": y, "valid": valid,
        "smooth": smooth, "error": error,
        "metadata": {
            "wavelength_frame": "observed", "wavelength_unit": "Angstrom",
            "normalization": "(valid flux - mean) / standard deviation",
            "smoothing": "Gaussian sigma=1.5 pixels (1.2 Angstrom), independent valid runs",
            "gaps": "Invalid flux or nonpositive/nonfinite inverse variance stays missing",
            "display_limits": "Smoothed 0.1/99.9 percentiles with supported peak protection and 10% padding; outside points marked with triangles",
            "limitations": "Inverse variance is available for checks; original pipeline pixel bitmasks are unavailable",
        },
    }

def legacy_display_limits(arr, min_run=3):
    axis_valid = arr['valid'].copy()
    short = []
    for start, stop in _runs(arr['valid']):
        if stop-start < min_run:
            axis_valid[start:stop] = False
            short.append({'start_angstrom': float(arr['wave'][start]),
                          'end_angstrom': float(arr['wave'][stop-1]), 'pixels': int(stop-start)})
    if not axis_valid.any(): raise ValueError('No contiguous samples for display range')
    low, high = np.quantile(arr['flux'][axis_valid], [.001, .999])
    low = min(float(low), float(np.min(arr['smooth'][axis_valid])))
    high = max(float(high), float(np.max(arr['smooth'][axis_valid])))
    pad = max(.1*(high-low), .05)
    return [low-pad, high+pad], short


def supported_display_limits(arr, min_run=3):
    """Choose display bounds, never delete or alter spectral samples.

    Freeze the approved preview's column-C rule. Pixel errors, when present,
    refer to the unsmoothed flux; ratios are invariant to affine normalization.
    Arrays without uncertainties use only broad interior morphology support.
    This is an axis policy, not an astrophysical line or bad-pixel classifier.
    """
    y=np.asarray(arr['smooth']);valid=np.asarray(arr['valid'],bool)&np.isfinite(y)
    axis_valid=valid.copy();short=[];runs=list(_runs(valid))
    for l,h in runs:
        if h-l<min_run:
            axis_valid[l:h]=False
            short.append({'start_angstrom':float(arr['wave'][l]),'end_angstrom':float(arr['wave'][h-1]),'pixels':int(h-l)})
    if not axis_valid.any():raise ValueError('No contiguous samples for display range')
    low,high=map(float,np.quantile(y[axis_valid],[.001,.999]));padding=max(.1*(high-low),.05)
    base_low,base_high=low-padding,high+padding
    raw=np.asarray(arr['flux']);error=arr.get('error')
    if error is not None:error=np.asarray(error)
    protected=[];unsupported=0
    for l,h in runs:
        if h-l<min_run:continue
        for sign in [-1,1]:
            peaks,_=find_peaks(sign*y[l:h])
            for p in peaks:
                i=int(l+p)
                if base_low<=y[i]<=base_high:continue
                ix=np.arange(max(0,i-50),min(len(y),i+51));ix=ix[(ix!=i)&valid[ix]]
                if len(ix)<20:continue
                background=float(np.median(y[ix]));amplitude=sign*(y[i]-background)
                if amplitude<=0:continue
                a,b=i,i
                while a>l and sign*(y[a-1]-background)>=amplitude*.5:a-=1
                while b+1<h and sign*(y[b+1]-background)>=amplitude*.5:b+=1
                width=int(b-a+1);interior=min(i-l,h-1-i)>=6
                if error is not None and np.isfinite(error[i]) and error[i]>0:
                    local_error=error[ix];local_error=local_error[np.isfinite(local_error)&(local_error>0)]
                    if not len(local_error):continue
                    ratio=float((1/error[i]**2)/np.median(1/local_error**2))
                    snr=float(abs(raw[i]-np.median(raw[ix]))/error[i])
                    keep=snr>=5 and ((ratio>=.1 and interior) or width>=8)
                else:
                    ratio=snr=None
                    keep=width>=8 and interior
                if keep:
                    low=min(low,float(y[i]));high=max(high,float(y[i]))
                    protected.append({'wavelength_angstrom':float(arr['wave'][i]),'half_height_width_pixels':width,
                                      'relative_ivar':ratio,'raw_residual_snr':snr})
                else:unsupported+=1
    pad=max(.1*(high-low),.05)
    audit={'display_policy':DISPLAY_POLICY,'quantiles':[.001,.999],'padding_fraction':.1,
           'supported_peak_count':len(protected),'supported_peaks':protected,
           'unsupported_outside_candidates':unsupported,'uncertainties_available':error is not None,
           'spectral_samples_modified':False}
    return [float(low-pad),float(high+pad)],short,audit


def display_limits(arr, min_run=3, policy=DISPLAY_POLICY):
    if policy==LEGACY_DISPLAY_POLICY:return legacy_display_limits(arr,min_run)
    if policy!=DISPLAY_POLICY:raise ValueError('Unknown display policy: '+policy)
    bounds,short,_=supported_display_limits(arr,min_run)
    return bounds,short

def wavelength_bounds(arr):
    """Extent of the actually plotted, usable spectrum, independent of survey."""
    wave=np.asarray(arr['wave'])
    good=np.asarray(arr['valid'],dtype=bool)&np.isfinite(wave)&np.isfinite(arr['smooth'])
    if good.sum()<2:raise ValueError('Too few usable wavelengths for plotting')
    lo,hi=float(wave[good].min()),float(wave[good].max())
    if hi<=lo:raise ValueError('Wavelength extent must be positive')
    return lo,hi


def render(arr, path, min_run=3, xlim=None, x_margin_fraction=DEFAULT_X_MARGIN,
           ylim=None, physical_flux=False, display_policy=DISPLAY_POLICY):
    """Plot the full usable wavelength extent with 2% horizontal margins.

    An explicit xlim is only for reproducing historical range-control experiments.
    It is never inferred from the survey name or the DESI storage grid.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator
    bounds, short = display_limits(arr, min_run, policy=display_policy)
    if ylim is not None:bounds=list(ylim)
    y, x = arr['smooth'], arr['wave']
    upper, lower = np.isfinite(y) & (y > bounds[1]), np.isfinite(y) & (y < bounds[0])
    fig, ax = plt.subplots(figsize=(12, 4), dpi=128)
    fig.subplots_adjust(left=.065, right=.99, bottom=.15, top=.95)
    ax.plot(x, y, color='#175ea8', lw=.8)
    assert 0 <= x_margin_fraction <= .2
    data_xlim=wavelength_bounds(arr)
    range_policy='native_valid_coverage' if xlim is None else 'explicit_override'
    if xlim is None:xlim=data_xlim
    padding=(xlim[1]-xlim[0])*x_margin_fraction
    display_xlim=(xlim[0]-padding,xlim[1]+padding)
    ylabel=(r'Flux density [$10^{-17}$ erg s$^{-1}$ cm$^{-2}$ $\AA^{-1}$]' if physical_flux else 'Standardized flux density')
    ax.set(xlim=display_xlim, ylim=bounds, xlabel='Observed wavelength [Angstrom]', ylabel=ylabel)
    ax.xaxis.set_major_locator(MultipleLocator(500)); ax.xaxis.set_minor_locator(MultipleLocator(100))
    ax.grid(alpha=.15)
    inset=.025*(bounds[1]-bounds[0])
    for mask, height, marker in [(upper,bounds[1]-inset,'^'),(lower,bounds[0]+inset,'v')]:
        if mask.any(): ax.scatter(x[mask], np.full(mask.sum(),height), marker=marker, s=24, color='#bb3333', zorder=4)
    if display_policy==LEGACY_DISPLAY_POLICY and (upper.any() or lower.any()):
        ax.text(.99,.97,'Triangles: samples outside display range',transform=ax.transAxes,ha='right',va='top',fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path,dpi=128,pil_kwargs={'compress_level':1});plt.close(fig)
    return {'ylim':bounds,'xlim':list(display_xlim),'data_xlim':list(data_xlim),'range_policy':range_policy,
            'x_margin_fraction':x_margin_fraction, 'physical_flux':physical_flux,
            'short_valid_segments_excluded_from_axis_only':short,
            'clipped_above':int(upper.sum()), 'clipped_below':int(lower.sum()),
            'flux_smoothing_and_gaps_unchanged':True, 'display_policy':display_policy,
            'ylim_source':'explicit_shared_override' if ylim is not None else 'automatic',
            'clipping_text_shown':display_policy==LEGACY_DISPLAY_POLICY and bool(upper.any() or lower.any()),'size':[1536,512]}


def resample(wave, flux, good, grid):
    order = np.argsort(wave)
    wave, flux, good = wave[order], flux[order], good[order]
    step = float(np.median(np.diff(wave)))
    indices = np.flatnonzero(good)
    breaks = np.flatnonzero((np.diff(indices)>1) | (np.diff(wave[indices])>2.5*step))+1
    result = np.full(grid.shape, np.nan)
    for segment in np.split(indices, breaks):
        if len(segment)<2:
            continue
        inside = (grid>=wave[segment[0]]) & (grid<=wave[segment[-1]])
        result[inside] = np.interp(grid[inside], wave[segment], flux[segment])
    return result


def normalize(wave, flux, ivar=None):
    from scipy.ndimage import gaussian_filter1d
    valid = np.isfinite(flux)
    assert valid.sum()>100
    scale = np.std(flux[valid])
    if scale<=np.finfo(float).tiny:
        scale = 1.
    y = np.full(flux.shape, np.nan)
    y[valid] = (flux[valid]-np.mean(flux[valid]))/scale
    smooth = np.full(flux.shape, np.nan)
    for start, stop in _runs(valid):
        smooth[start:stop] = gaussian_filter1d(y[start:stop], 1.5, mode='nearest', truncate=4.)
    result={'wave': wave, 'flux': y, 'smooth': smooth, 'valid': valid}
    if ivar is not None:
        error=np.full(flux.shape,np.nan);good=valid&np.isfinite(ivar)&(ivar>0)
        error[good]=1/np.sqrt(ivar[good])/scale;result['error']=error
    return result


def physical_spectrum(wave, flux, ivar=None):
    """Smooth in physical flux units without independently rescaling CL epochs."""
    wave,flux=np.asarray(wave,float),np.asarray(flux,float)
    valid=np.isfinite(wave)&np.isfinite(flux)
    if valid.sum()<100:raise ValueError('Too few valid physical-flux samples')
    smooth=np.full(flux.shape,np.nan)
    for start,stop in _runs(valid):
        smooth[start:stop]=gaussian_filter1d(flux[start:stop],SMOOTH_SIGMA_PIXELS,mode='nearest',truncate=4.)
    result={'wave':wave,'flux':flux,'smooth':smooth,'valid':valid}
    if ivar is not None:
        ivar=np.asarray(ivar,float);error=np.full(flux.shape,np.nan)
        good=valid&np.isfinite(ivar)&(ivar>0);error[good]=1/np.sqrt(ivar[good]);result['error']=error
    return result


def resample_inverse_variance(wave, ivar, good, grid):
    """Propagate independent input errors through the existing linear interpolation."""
    order=np.argsort(wave);wave,ivar,good=wave[order],ivar[order],good[order]
    indices=np.flatnonzero(good);step=float(np.median(np.diff(wave)))
    breaks=np.flatnonzero((np.diff(indices)>1)|(np.diff(wave[indices])>2.5*step))+1
    result=np.full(grid.shape,np.nan)
    for segment in np.split(indices,breaks):
        if len(segment)<2:continue
        x=wave[segment];inside=(grid>=x[0])&(grid<=x[-1]);g=grid[inside]
        right=np.searchsorted(x,g,side='right').clip(1,len(x)-1);left=right-1
        weight=(g-x[left])/(x[right]-x[left])
        variance=(1-weight)**2/ivar[segment[left]]+weight**2/ivar[segment[right]]
        result[inside]=1/variance
    return result


def prepare_survey_fits(path, survey, mode="full_coverage", normalize_flux=True, apply_pixel_mask=True):
    """Use all valid FITS coverage by default; keep old modes for explicit replay.

    Preserve the existing 0.8-A sampling, smoothing, masks and gap handling.
    The grid origin is a sampling convention, not a wavelength cutoff.
    """
    from astropy.io import fits
    if mode not in {"fixed", "axis_only", "full_coverage"}:
        raise ValueError("Unknown wavelength-range mode")
    with fits.open(path) as h:
        d=h[1].data
        if survey.upper()=="SDSS":
            w=10.**np.asarray(d['loglam'],float);f=np.asarray(d['flux'],float)
            iv=np.asarray(d['ivar'],float);mask=np.asarray(d['and_mask'])
        elif survey.upper()=="LAMOST":
            w=np.asarray(d['WAVELENGTH'][0],float);f=np.asarray(d['FLUX'][0],float)
            iv=np.asarray(d['IVAR'][0],float);mask=np.asarray(d['ANDMASK'][0])
        else:raise ValueError("Survey must be SDSS or LAMOST")
    good=np.isfinite(w)&np.isfinite(f)&np.isfinite(iv)&(iv>0)
    if apply_pixel_mask:good &= mask==0
    if not good.any():raise ValueError("No valid spectral samples")
    if mode=="full_coverage":
        lo,hi=float(w[good].min()),float(w[good].max())
        grid=3600+.8*np.arange(int(np.ceil((lo-3600)/.8)),int(np.floor((hi-3600)/.8))+1)
    else:
        grid=WAVE.copy();good &= (w>=3600)&(w<=9824)
    values=resample(w,f,good,grid)
    precision=resample_inverse_variance(w,iv,good,grid)
    arr=normalize(grid,values,precision) if normalize_flux else physical_spectrum(grid,values,precision)
    xlim=(3600,9824) if mode=="fixed" else wavelength_bounds(arr)
    return arr,xlim
