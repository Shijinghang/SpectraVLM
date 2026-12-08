import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code/spectral_llm'))
from spectral_llm.data.rendering import (WAVE,prepare_spectrum,prepare_survey_fits,render,wavelength_bounds,
    physical_spectrum,display_limits,legacy_display_limits,DISPLAY_POLICY,resample_inverse_variance)


def test_desi_uses_valid_edges_with_default_margins(tmp_path):
    flux=np.sin(WAVE/200)
    ivar=np.ones_like(flux)
    ivar[:50]=0;ivar[-70:]=0;ivar[1000:1050]=0
    arr=prepare_spectrum(flux,ivar)
    result=render(arr,tmp_path/'desi.png')
    lo,hi=WAVE[50],WAVE[-71]
    assert result['data_xlim']==[lo,hi]
    assert result['range_policy']=='native_valid_coverage'
    np.testing.assert_allclose(result['xlim'],[lo-.02*(hi-lo),hi+.02*(hi-lo)])
    assert np.isnan(arr['smooth'][1000:1050]).all()


@pytest.mark.parametrize('survey',['SDSS','LAMOST'])
def test_fits_default_keeps_coverage_outside_desi_window(tmp_path,survey):
    wave=np.linspace(3200.,11000.,600)
    flux=np.cos(wave/300)+2
    ivar=np.ones_like(wave);ivar[:4]=0;ivar[-5:]=0
    mask=np.zeros_like(wave,dtype=np.int32);mask[200:205]=1
    if survey=='SDSS':
        cols=[fits.Column(name=n,format=f,array=a) for n,f,a in
              [('loglam','D',np.log10(wave)),('flux','D',flux),('ivar','D',ivar),('and_mask','J',mask)]]
    else:
        cols=[fits.Column(name=n,format=f'{len(wave)}{f}',array=[a]) for n,f,a in
              [('WAVELENGTH','D',wave),('FLUX','D',flux),('IVAR','D',ivar),('ANDMASK','J',mask)]]
    path=tmp_path/f'{survey}.fits'
    fits.HDUList([fits.PrimaryHDU(),fits.BinTableHDU.from_columns(cols)]).writeto(path)
    arr,extent=prepare_survey_fits(path,survey)
    assert extent==wavelength_bounds(arr)
    assert extent[0]<3600 and extent[1]>9824
    assert abs(extent[0]-wave[4])<.81 and abs(extent[1]-wave[-6])<.81
    assert np.isnan(arr['smooth'][(arr['wave']>wave[200])&(arr['wave']<wave[204])]).all()
    result=render(arr,tmp_path/f'{survey}.png')
    assert result['xlim'][0]<extent[0] and result['xlim'][1]>extent[1]
    old,_=prepare_survey_fits(path,survey,mode='fixed')
    assert old['wave'][0]==3600 and old['wave'][-1]==9824


def test_explicit_historical_axis_override_remains_available(tmp_path):
    arr=prepare_spectrum(np.sin(WAVE/200),np.ones_like(WAVE))
    result=render(arr,tmp_path/'old.png',xlim=(3600,9824),x_margin_fraction=0)
    assert result['xlim']==[3600,9824]
    assert result['range_policy']=='explicit_override'


def test_two_epochs_keep_physical_brightness_and_shared_scale(tmp_path):
    wave=np.linspace(3400,10200,800)
    bright=2+np.exp(-((wave-6000)/180)**2)*10
    bright[200:210]=np.nan
    a=physical_spectrum(wave,bright)
    b=physical_spectrum(wave,bright*.2)
    np.testing.assert_allclose(b['smooth'],a['smooth']*.2,equal_nan=True)
    assert np.isnan(a['smooth'][200:210]).all()
    plots=[render(arr,tmp_path/f'{i}.png',ylim=[0,13],physical_flux=True) for i,arr in enumerate([a,b])]
    assert all(p['ylim']==[0,13] and p['physical_flux'] for p in plots)


def test_low_weight_spike_does_not_flatten_the_display_or_change_data(tmp_path):
    flux=.2*np.sin(WAVE/100);ivar=np.ones_like(flux)*100
    flux[3000]=1000;ivar[3000]=1e-6
    arr=prepare_spectrum(flux,ivar);saved={k:arr[k].copy() for k in ['wave','flux','smooth','valid']}
    before,_=legacy_display_limits(arr);after,_=display_limits(arr)
    assert np.ptp(after)<np.ptp(before)/5
    result=render(arr,tmp_path/'spike.png')
    assert result['display_policy']==DISPLAY_POLICY and result['clipped_above']>0
    assert result['clipping_text_shown'] is False
    for k,v in saved.items():np.testing.assert_array_equal(arr[k],v)


def test_supported_narrow_emission_remains_visible():
    pixels=np.arange(len(WAVE));flux=.05*np.sin(WAVE/100)+20*np.exp(-.5*((pixels-4000)/1.5)**2)
    arr=prepare_spectrum(flux,np.ones_like(flux)*100)
    bounds,_=display_limits(arr)
    assert bounds[1]>np.nanmax(arr['smooth'])


def test_resampling_propagates_variance_without_bridging_gaps():
    wave=np.arange(7,dtype=float);ivar=np.ones(7)*4;good=np.ones(7,dtype=bool);good[3]=False
    grid=np.arange(0,6.5,.5)
    result=resample_inverse_variance(wave,ivar,good,grid)
    np.testing.assert_allclose(result[0],4)
    np.testing.assert_allclose(result[1],8) # 0.5^2/4 + 0.5^2/4 = 1/8
    assert np.isnan(result[(grid>2)&(grid<4)]).all()
