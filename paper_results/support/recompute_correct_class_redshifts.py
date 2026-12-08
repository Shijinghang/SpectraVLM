"""Paper-only rescoring of frozen outputs, conditional on correct classification."""
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

import build_prediction_results as figures

ROOT, PAPER = figures.ROOT, figures.PAPER


def score(labels, answers, old):
    updated = copy.deepcopy(old)
    for cls in ('GALAXY', 'QSO'):
        reference_ids = sorted(t for t, r in labels.items() if r['class'] == cls)
        correct_ids = [t for t in reference_ids if answers[t]['class'] == cls]
        valid_ids = [t for t in correct_ids if answers[t]['redshift'] is not None]
        all_valid = [t for t in reference_ids if answers[t]['redshift'] is not None]
        assert len(reference_ids) == old['redshift_by_class'][cls]['eligible']
        assert len(all_valid) == old['redshift_by_class'][cls]['valid']
        # Confirm the original, unconditioned metric before changing the mask.
        if all_valid:
            reference = np.array([labels[t]['redshift'] for t in all_valid])
            predicted = np.array([answers[t]['redshift'] for t in all_valid])
            original = figures.regression(reference, predicted)
            for k in ('mae', 'nmad'):
                assert np.isclose(original[k], old['redshift_by_class'][cls][k], rtol=1e-10)
        r = dict(reference_objects=len(reference_ids), eligible=len(correct_ids),
                 valid=len(valid_ids), missing=len(correct_ids)-len(valid_ids),
                 excluded_misclassified=len(reference_ids)-len(correct_ids),
                 selected_ids_sha256=hashlib.sha256('\n'.join(valid_ids).encode()).hexdigest(),
                 mae=None, mse=None, nmad=None, outlier_count_gt_0_15=0,
                 outlier_fraction_gt_0_15_valid=None)
        if valid_ids:
            reference = np.array([labels[t]['redshift'] for t in valid_ids], dtype=float)
            predicted = np.array([answers[t]['redshift'] for t in valid_ids], dtype=float)
            assert np.isfinite(reference).all() and np.isfinite(predicted).all()
            d = (predicted-reference)/(1+reference)
            r.update(mae=float(np.mean(abs(predicted-reference))),
                     mse=float(np.mean((predicted-reference)**2)),
                     nmad=float(1.4826*np.median(abs(d-np.median(d)))),
                     outlier_count_gt_0_15=int(np.count_nonzero(abs(d)>.15)),
                     outlier_fraction_gt_0_15_valid=float(np.mean(abs(d)>.15)))
            assert np.isclose(r['mae'], mean_absolute_error(reference, predicted), rtol=1e-12)
            assert np.isclose(r['mse'], mean_squared_error(reference, predicted), rtol=1e-12)
        r['outlier_count_gt_0.15'] = r.pop('outlier_count_gt_0_15')
        r['outlier_fraction_gt_0.15_valid'] = r.pop('outlier_fraction_gt_0_15_valid')
        updated['redshift_by_class'][cls] = r
    assert updated['classification'] == old['classification']
    return updated


def main():
    aggregate = figures.read(figures.METRICS)
    hashes = {}
    data = {v: figures.load(v, aggregate[v], hashes) for v in figures.VIEWS}
    result = {v: score(d['labels'], d['answers'], aggregate[v]) for v,d in data.items()}
    baseline = figures.read(PAPER/'support/table2_baselines_v2_results.json')
    parser = ROOT/'code/spectral_llm/spectral_llm/evaluation/answers.py'
    spec = importlib.util.spec_from_file_location('conditional_parser',parser)
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    for entry in baseline['conditions']:
        model, survey = entry['model_key'],entry['survey']
        for name, digest in entry['source_hashes'].items():
            assert figures.sha(ROOT/name) == digest,name
            hashes[name] = digest
        view = {'DESI':'desi_joint','LAMOST':'lamost_paired_joint','SDSS':'sdss_spectrum'}[survey]
        labels = data[view]['labels']
        if model == 'base':
            folder = ROOT/'results/table2_baselines_v2/base'/survey
            protocol = figures.read(folder/'protocol.json')
            assert figures.sha(parser) == protocol['implementation_sha256']['code/spectral_llm/spectral_llm/evaluation/answers.py']
            rows = [json.loads(s) for s in (folder/'predictions.jsonl').read_text().splitlines()]
            answers = {str(r['target_id']): module.parse(r['generated'], output_schema='direct') for r in rows}
            hashes[str(parser.relative_to(ROOT))] = figures.sha(parser)
        else:
            rows = figures.read(ROOT/'results/table2_baselines_v2'/model/'evaluation'/survey/'predictions.json')
            answers = {}
            for r in rows:
                t = str(r['target_id'])
                assert r['class'] == labels[t]['class']
                if labels[t]['redshift'] is not None:
                    assert math.isclose(r['redshift'],labels[t]['redshift'],rel_tol=1e-12)
                z = r['predicted_redshift']
                answers[t] = {'class':r['predicted_class'],'redshift':float(z) if isinstance(z,(int,float)) and math.isfinite(z) and z>=0 else None}
        assert len(answers) == len(rows) == len(labels) and set(answers) == set(labels)
        result[model+':'+survey] = score(labels,answers,entry['metrics'])
    for key,row in result.items():
        c = row['classification']['confusion']
        for cls in ('GALAXY','QSO'):
            r = row['redshift_by_class'][cls]
            assert r['eligible'] == c[cls][cls]
    assert result['base:DESI']['redshift_by_class']['QSO']['valid'] == 23
    artifact = {'date':'2026-11-12','scoring':'Redshift metrics on correctly classified objects with valid numerical redshift predictions; classification uses all test objects.',
                'source_sha256':hashes,'conditions':result,'conditions_checked':len(result),
                'classification_metrics_unchanged':True,'predictions_and_labels_modified':False,
                'mask_verified_against_confusion_diagonals':True,'sklearn_mae_mse_crosscheck':True,
                'outlier_filtering':False,'threshold':.15}
    expected = figures.read(PAPER/'support/correct_class_redshift_metrics.json')['conditions']
    assert result == expected, 'Recomputed scores differ from the paper reference'
    figures.OUTPUT.mkdir(parents=True, exist_ok=True)
    (figures.OUTPUT/'correct_class_redshift_metrics.json').write_text(json.dumps(artifact,indent=2)+'\n')
    for k,row in result.items():
        print(k,[(c,r['valid'],round(r['mae'],6),round(r['nmad'],6),round(100*r['outlier_fraction_gt_0.15_valid'],3)) for c,r in row['redshift_by_class'].items()])


if __name__ == '__main__':main()
