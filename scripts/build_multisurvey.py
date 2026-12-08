#!/usr/bin/env python3
"""Explicit stages for the frozen DESI+LAMOST corpus; all stages resumable."""
import argparse


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['acquire','repair_sdss','render','catalog','qa','export'])
    args=parser.parse_args()
    if args.stage=='acquire':
        from multisurvey.acquisition import download
        download('LAMOST');download('SDSS')
    elif args.stage=='repair_sdss':
        from multisurvey.acquisition import repair_sdss_routes
        repair_sdss_routes()
    elif args.stage=='render':
        from multisurvey.imaging import render_existing,export_existing
        render_existing();export_existing()
    elif args.stage=='catalog':
        from multisurvey.catalog import run
        run()
    elif args.stage=='qa':
        from multisurvey.qa import run
        run()
    elif args.stage=='export':
        from multisurvey.exporting import tests,build
        tests();build()


if __name__=='__main__':main()
