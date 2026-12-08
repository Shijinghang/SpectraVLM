import hashlib
import json
import time
import os
import threading
from pathlib import Path
import numpy as np
from project_utils import ROOT, read, write, sha

CFG = read(ROOT/os.environ.get('SPECTRA_MULTISURVEY_CONFIG', 'configs/multisurvey_v1.json'))
GEN = ROOT/CFG['generation_root']
RAW = ROOT/CFG['raw_root']
TRAIN = ROOT/CFG['train_output']
TEST = ROOT/CFG['test_output']
RUN = ROOT/'results'/CFG['run']
CLASSES = ['STAR', 'GALAXY', 'QSO']


def runtime_gpu_ids():
    """Allow device placement to change without changing the frozen data recipe."""
    path=RUN/'runtime_overrides.json'
    value=read(path).get('gpu_ids',CFG['gpu_ids']) if path.exists() else CFG['gpu_ids']
    parts=str(value).split(',')
    assert len(parts)==4 and all(p.isdigit() for p in parts) and len(set(parts))==4,'Expected four distinct GPU indices'
    return ','.join(parts)


def stable(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def status(stage, **extra):
    data = {'stage': stage, 'updated_unix': time.time(), **extra}
    write(GEN/'progress'/f'{stage}.json',data)
    # Acquisition and catalog lookup run in separate processes. Unique temporary
    # names keep their shared summary atomic without racing over status.json.tmp.
    GEN.mkdir(parents=True,exist_ok=True)
    tmp=GEN/f'.status.{os.getpid()}.{threading.get_ident()}.tmp'
    tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(GEN/'status.json')
    print(json.dumps(data), flush=True)


def images(row):
    return row.get('images') or ([row['image']] if row.get('image') else [])


def jsonl(path):
    p = Path(path)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def append(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f: f.write(json.dumps(obj, ensure_ascii=False, allow_nan=False)+'\n')


def clean(obj):
    if isinstance(obj, dict): return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [clean(v) for v in obj]
    if isinstance(obj, np.generic): obj = obj.item()
    if isinstance(obj, float) and not np.isfinite(obj): return None
    return obj


def frozen_write(path, value):
    path = Path(path)
    if path.exists():
        assert read(path) == value, f'Frozen artifact changed: {path}'
    else: write(path, value)


def student_system(explain=False, modality='spectrum'):
    text = ('Use the provided observations. Return only valid JSON with class '
            '(STAR, GALAXY or QSO) and redshift (a number rounded to three decimal '
            'places for GALAXY/QSO, or null for STAR). Do not use Markdown.')
    if explain:
        text += (' Also include evidence (a list) and reason (an English explanation). '
                 'Each evidence item has source (spectrum, photometry or astrometry), '
                 'measurements (a list of catalog measurement IDs, empty for spectrum), '
                 'feature (an observation), observed_wavelength_angstrom (number or null), '
                 'and line_identification (name or null). Explain the conclusion using '
                 'the strongest available observations and acknowledge uncertainty. '
                 'Distinguish calculated expected wavelengths from visible features. '
                 'Empty evidence is allowed. Wavelengths are observed-frame Angstroms.')
        if modality == 'catalog_only':
            text += ' No spectrum is provided. Explain classification only; do not explain the numerical photometric redshift.'
        else:
            text += ' If identified visible lines support redshift, include a verified wavelength/redshift calculation in reason.'
    else: text += ' Do not output evidence or reason.'
    return text
