#!/usr/bin/env python3
"""Install a downloaded SpectraVLM dataset snapshot into a code checkout."""
import argparse
import hashlib
import io
from pathlib import Path
import re
import shutil
import tarfile
from tempfile import NamedTemporaryFile

from project_utils import ROOT, read, sha


PNG_PATH = re.compile(r'data/images/([a-f0-9]{2})/([a-f0-9]{64})\.png')


def write_asset(dest, stream):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            shutil.copyfileobj(stream, output, length=8 * 1024**2)
            output.close()
            temporary.replace(dest)
        finally:
            temporary.unlink(missing_ok=True)


def copy_files(snapshot, checkout, skip_specialists):
    for kind in ('data', 'results'):
        for src in sorted((snapshot / kind).rglob('*')):
            if not src.is_file():
                continue
            relative = src.relative_to(snapshot)
            if skip_specialists and relative.parts[:2] == ('data', 'baselines'):
                continue
            dest = checkout / relative
            if dest.exists():
                if sha(src) != sha(dest):
                    raise ValueError(f'Existing file differs from snapshot: {dest}')
            else:
                with src.open('rb') as stream:
                    write_asset(dest, stream)


def unpack_images(snapshot, checkout, manifest):
    seen = set()
    for shard in manifest['shards']:
        relative = Path(shard['path'])
        if relative.parent != Path('spectra') or not re.fullmatch(r'spectra-\d{3}\.tar', relative.name):
            raise ValueError(f'Invalid shard name: {relative}')
        path = snapshot / relative
        if sha(path) != shard['sha256']:
            raise ValueError(f'Wrong archive checksum: {path}')
        count = 0
        with tarfile.open(path, 'r:') as archive:
            for member in archive:
                match = PNG_PATH.fullmatch(member.name)
                if not member.isfile() or not match or not match[2].startswith(match[1]):
                    raise ValueError(f'Invalid archive member: {member.name}')
                if member.name in seen:
                    raise ValueError(f'Duplicate archive member: {member.name}')
                with archive.extractfile(member) as stream:
                    contents = stream.read()
                if hashlib.sha256(contents).hexdigest() != match[2]:
                    raise ValueError(f'Wrong image checksum: {member.name}')
                dest = checkout / member.name
                if dest.exists():
                    if sha(dest) != match[2]:
                        raise ValueError(f'Existing image differs from snapshot: {dest}')
                else:
                    write_asset(dest, io.BytesIO(contents))
                seen.add(member.name)
                count += 1
        if count != shard['members']:
            raise ValueError(f'Wrong archive member count: {path}')
    if len(seen) != manifest['unique_images']:
        raise ValueError('Wrong total image count')
    return len(seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('--checkout', type=Path, default=ROOT)
    parser.add_argument('--skip-images', action='store_true')
    parser.add_argument('--skip-specialists', action='store_true')
    args = parser.parse_args()
    snapshot = args.snapshot.resolve()
    checkout = args.checkout.resolve()
    manifest = read(snapshot / 'image_shards.json')
    if snapshot == checkout or snapshot.is_relative_to(checkout):
        parser.error('put the downloaded snapshot outside the code checkout')
    copy_files(snapshot, checkout, args.skip_specialists)
    if not args.skip_images:
        count = unpack_images(snapshot, checkout, manifest)
        print(f'Installed and verified {count:,} spectrum images.')
    print(f'Installed dataset and frozen results in {checkout}')


if __name__ == '__main__':
    main()
