#!/usr/bin/env python3
"""Render each spectrum over its own usable observed wavelength coverage."""
import argparse
from project_utils import ROOT,write
from spectral_llm.data.rendering import prepare_spectrum,prepare_survey_fits,render,_safe_pickle_loads,DEFAULT_X_MARGIN

def main():
 p=argparse.ArgumentParser();source=p.add_mutually_exclusive_group(required=True)
 source.add_argument('--target-id');source.add_argument('--fits')
 p.add_argument('--survey',choices=['SDSS','LAMOST']);p.add_argument('--range',dest='range_mode',choices=['fixed','axis_only','full_coverage'],default='full_coverage',help='Use full valid coverage by default; fixed/axis_only replay historical SDSS/LAMOST controls')
 p.add_argument('--store',default='data/raw/desi.lmdb');p.add_argument('--output',required=True)
 p.add_argument('--x-margin',type=float,default=DEFAULT_X_MARGIN,help='Fraction of actual wavelength span added at each edge (default: 2%%)');args=p.parse_args()
 if not 0<=args.x_margin<=.2:p.error('--x-margin must be between 0 and 0.2')
 if args.fits:
  if not args.survey:p.error('--fits requires --survey')
  arr,xlim=prepare_survey_fits(ROOT/args.fits,args.survey,args.range_mode)
  if args.range_mode=='full_coverage':xlim=None
 else:
  import lmdb
  with lmdb.open(str(ROOT/args.store),readonly=True,lock=False,readahead=False) as env:
   with env.begin() as tx:
    raw=tx.get(args.target_id.encode());assert raw is not None,'Target not in retained spectral subset'
    sample=_safe_pickle_loads(raw)
  if args.range_mode!='full_coverage':p.error('Historical --range modes only apply to SDSS/LAMOST FITS')
  spectrum=sample.get('spectrum',sample)
  arr=prepare_spectrum(spectrum['flux'],spectrum['ivar']);xlim=None
 path=ROOT/args.output;metadata=render(arr,path,xlim=xlim,x_margin_fraction=args.x_margin)
 write(path.with_suffix('.json'),{'target_id':args.target_id,'fits':args.fits,'survey':args.survey,'range':args.range_mode,'plot':metadata})
 print(path)
if __name__=='__main__':main()
