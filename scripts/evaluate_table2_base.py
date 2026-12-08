#!/usr/bin/env python3
"""Raw Qwen base on exactly the main table's direct-output inputs."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from project_utils import ROOT, read, write, sha
import evaluate as evaluation

CFG = read(ROOT / 'configs/table2_baselines_v2.json')


def load_raw(cfg, adapter=None):
    import torch
    from transformers import Qwen3_5ForConditionalGeneration
    from spectral_llm.training.vl_baseline import configure_qwen35_fast_kernels
    assert str(adapter) == str(ROOT / cfg['model'])
    configure_qwen35_fast_kernels(cfg)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(str(ROOT / cfg['model']),
        local_files_only=True, dtype=torch.bfloat16, attn_implementation=cfg['attention_implementation'])
    assert not hasattr(model, 'peft_config'), 'Raw base must not load any adapter'
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--view', choices=list(CFG['base_views']), required=True)
    p.add_argument('--gpus', required=True)
    p.add_argument('--worker', action='store_true')
    p.add_argument('--rank', type=int, default=0)
    p.add_argument('--limit', type=int, default=0)
    args = p.parse_args()
    out = ROOT / CFG['output'] / 'base' / args.view
    if args.limit:
        out = out / f'smoke{args.limit}'
    out.mkdir(parents=True, exist_ok=True)
    reference_view = {'DESI': 'desi_joint', 'LAMOST': 'lamost_paired_joint', 'SDSS': 'sdss_spectrum'}[args.view]
    cfg = read(ROOT / f'configs/eval_paper/{reference_view}.json')
    cfg.update(model_name='Qwen3.5-9B raw base, frozen Table 2 direct protocol',
        checkpoint=CFG['model'], gpus=args.gpus, world_size=len(args.gpus.split(',')),
        evaluation_batch_size=CFG['base_batch'], output=str(out.relative_to(ROOT)),
        scope='Unmodified raw pretrained weights; no LoRA/domain vision weights, no labels at inference. '
        'Identical Table 2 questions, plots, catalog, thinking-off greedy64 decoding and strict parser. '
        'Missing, format failures and truncation are retained.')
    args.config = str((out / 'config.json').relative_to(ROOT))
    if args.worker:
        import spectral_llm.training.vl_baseline as vl
        vl.load_vl = load_raw
        return evaluation.worker(args, cfg, out)
    with (out / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / 'COMPLETED').exists():
            assert read(out / 'verification.json')['passed']
            return
        data = ROOT / cfg['data']
        report = read(data / 'report.json')
        for path, digest in report['file_sha256'].items():
            assert sha(data / path) == digest, path
        model = ROOT / CFG['model']
        paths = [Path(__file__), ROOT / 'scripts/evaluate.py', ROOT / 'scripts/score.py',
            ROOT / 'code/spectral_llm/spectral_llm/training/vl_baseline.py',
            ROOT / 'code/spectral_llm/spectral_llm/evaluation/answers.py',
            ROOT / 'code/spectral_llm/spectral_llm/evaluation/metrics.py']
        protocol = {'config': cfg, 'limit': args.limit, 'data_directory': str(data),
            'checkpoint': str(model), 'checkpoint_metadata': {'checkpoint_type': 'raw_pretrained_base', 'adapter_loaded': False},
            'checkpoint_sha256': {p.name: sha(p) for p in model.iterdir() if p.is_file()},
            'file_sha256': report['file_sha256'], 'implementation_sha256': {str(p.relative_to(ROOT)): sha(p) for p in paths},
            'model_name': cfg['model_name'], 'scope': cfg['scope'],
            'generation': {'max_new_tokens': 64, 'do_sample': False, 'enable_thinking': False}}
        for file, value in [('config.json', cfg), ('protocol.json', protocol)]:
            if (out / file).exists():
                assert read(out / file) == value, file
            else:
                write(out / file, value)
        children = []
        try:
            for rank, gpu in enumerate(args.gpus.split(',')):
                with (out / f'worker{rank}.log').open('ab', buffering=0) as log:
                    children.append(subprocess.Popen([sys.executable, '-u', __file__, '--view', args.view,
                        '--gpus', args.gpus, '--worker', '--rank', str(rank), '--limit', str(args.limit)],
                        cwd=ROOT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': gpu, 'OMP_NUM_THREADS': '4',
                            'TOKENIZERS_PARALLELISM': 'false'}, stdout=log, stderr=subprocess.STDOUT))
            while any(c.poll() is None for c in children):
                if any(c.poll() not in (None, 0) for c in children):
                    raise RuntimeError('Raw-base worker failed; inspect worker logs')
                states = [read(p) for p in out.glob('worker*.json')]
                write(out / 'status.json', {'state': 'running', 'completed': sum(s['completed'] for s in states),
                    'total': len(evaluation.inputs(cfg, args.limit)), 'workers': states, 'updated_unix': time.time()})
                time.sleep(5)
            rows = [json.loads(s) for rank in range(cfg['world_size']) for s in
                    (out / f'predictions.rank{rank}.jsonl').read_text().splitlines()]
            expected = evaluation.inputs(cfg, args.limit)
            assert len(rows) == len(expected) == len({r['sample_id'] for r in rows})
            assert {r['sample_id'] for r in rows} == {r['sample_id'] for r in expected}
            (out / 'predictions.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
            write(out / 'status.json', {'state': 'completed', 'total': len(rows)})
            subprocess.run([sys.executable, 'scripts/score.py', '--evaluation', str(out)], cwd=ROOT, check=True)
            (out / 'COMPLETED').write_text('complete\n')
        finally:
            for child in children:
                if child.poll() is None:
                    child.terminate()
            for child in children:
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    child.kill()


if __name__ == '__main__':
    main()
