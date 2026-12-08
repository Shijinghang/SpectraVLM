"""Build a standalone main-results table from verified frozen metrics."""

import hashlib
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]
PAPER = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT / "results/paper_reproduction"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    computed = OUTPUT / "correct_class_redshift_metrics.json"
    if not computed.exists():
        computed = PAPER / "support/correct_class_redshift_metrics.json"
    baseline_path = PAPER / 'support/table2_baselines_v2_results.json'
    baseline = json.loads(baseline_path.read_text()) if baseline_path.exists() else None
    if baseline:
        assert baseline['complete'] and baseline['verified']
        baseline_rows = {(r['survey'], r['model']): r for r in baseline['conditions']}
        assert len(baseline_rows) == 9
    else:
        baseline_rows = {}
    conditioned = json.loads(computed.read_text())["conditions"]
    def displayed(row):
        c = row['classification']
        values = ['%.2f' % (100*c['accuracy']), '%.2f' % (100*c['macro_f1'])]
        for cls in ('GALAXY', 'QSO'):
            r = row['redshift_by_class'][cls]
            assert r['eligible'] == r['valid'] + r['missing']
            if r['valid']:
                assert abs(r['outlier_fraction_gt_0.15_valid']-r['outlier_count_gt_0.15']/r['valid']) < 1e-12
            values.extend(['%.3f' % (1000*r['nmad']) if r['nmad'] is not None else r'\ldots',
                           '%.5f' % r['mae'] if r['mae'] is not None else r'\ldots',
                           '%.2f' % (100*r['outlier_fraction_gt_0.15_valid']) if r['valid'] else r'\ldots'])
        return values
    panels = [
        ("DESI", 14744, "desi_joint", "desi_spectrum", "desi_catalog_only"),
        ("LAMOST", 12565, "lamost_paired_joint", "lamost_paired_spectrum", "lamost_paired_catalog_only"),
        ("SDSS", 12914, None, "sdss_spectrum", None),
    ]
    records = []
    panel_bodies = []
    for i, (survey, count, *views) in enumerate(panels):
        body = []
        if survey != 'SDSS':
            body.append(r"\multicolumn{10}{@{}l}{\textit{(%s) %s: $N=%s$}} \\" % (chr(97 + i), survey, format(count, ",")))
        comparison_models = [] if survey == "SDSS" else [
            ("Qwen3.5-9B (base)", "Image + C"),
            ("AstroCLIP + heads", "1D spectrum"),
            ("AION + heads", "1D spectrum"),
        ]
        for model, input_text in comparison_models:
            entry = baseline_rows.get((survey, model))
            if entry:
                row = conditioned[entry['model_key'] + ':' + survey]
                assert row['classification']['n'] == count
                values = displayed(row)
                body.append(' & '.join([model, input_text] + values) + r' \\')
                records.append({'survey': survey, 'model': model, 'input': input_text, 'status': 'verified_baseline',
                                'metrics': row, 'displayed_values': values})
            else:
                body.append(' & '.join([model, input_text]) + r' & \multicolumn{8}{c}{\textit{Pending}} \\')
                records.append({'survey': survey, 'model': model, 'input': input_text, 'status': 'pending_baseline', 'metrics': None})
        if comparison_models:
            body.append(r"\addlinespace[2pt]")
        first_visible = True
        for j, (view, input_text) in enumerate(zip(views, ["Image + C", "Image", "C"])):
            if view is None:
                continue
            else:
                label = r'\textbf{SpectraVLM}' if first_visible else ''
                first_visible = False
                row = conditioned[view]
                assert row["classification"]["n"] == count
                values = displayed(row)
                records.append({"survey": survey, 'model': 'SpectraVLM', "input": input_text, "view": view,
                                "status": "verified", "metrics": row, "displayed_values": values})
            body.append(" & ".join([label, input_text] + values) + r" \\")
        panel_bodies.append(body)

    body = panel_bodies[0] + [r'\midrule'] + panel_bodies[1]

    tex = r"""% Generated from verified results by support/build_main_results_table.py.
\begin{table}[htbp]
\caption{Classification and redshift performance on the DESI and LAMOST test samples.}
\label{tab:main_results}
\centering
\begingroup
\fontsize{9}{11}\selectfont
\setlength{\tabcolsep}{3pt}
\renewcommand{\arraystretch}{1.15}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrr@{}}
\toprule
 & & \multicolumn{2}{c}{Classification} & \multicolumn{3}{c}{Galaxy redshift} & \multicolumn{3}{c}{Quasar redshift} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}
Model & Input & Acc.$\uparrow$ & F1$_{\rm macro}\uparrow$ & $\sigma_{\rm NMAD}\downarrow$ & MAE$\downarrow$ & $\eta_{0.15}\downarrow$ & $\sigma_{\rm NMAD}\downarrow$ & MAE$\downarrow$ & $\eta_{0.15}\downarrow$ \\
 & & (\%) & (\%) & ($10^{-3}$) & & (\%) & ($10^{-3}$) & & (\%) \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular*}
\endgroup
\par\medskip
\begin{minipage}{\linewidth}
\fontsize{9}{11}\selectfont
\textit{Notes.} Image denotes a rendered spectrum; C denotes catalog text.
Spectrum specialists are compared with
the Image-only SpectraVLM rows. LAMOST uses the common 12,565-object
catalog-matched subset of its 13,002-object spectrum-only test.
Classification uses all test
objects; redshift metrics use each model's correctly classified galaxies
and quasars with numerical redshift predictions.
MAE is the mean absolute redshift
error; $\sigma_{\rm NMAD}=1.4826\,\mathrm{median}|d-\mathrm{median}(d)|$,
where $d=(z_{\rm pred}-z_{\rm ref})/(1+z_{\rm ref})$.
$\eta_{0.15}$ is the percentage of valid numerical predictions with
$|d|>0.15$ in this subset; no outliers are removed.
\end{minipage}
\end{table}

"""
    (OUTPUT / "main_results.tex").write_text(tex)
    sdss = tex.replace(
        'Classification and redshift performance on the DESI and LAMOST test samples.',
        'SDSS task-transfer performance of SpectraVLM on 12,914 spectral test objects.')
    sdss = sdss.replace(r'\label{tab:main_results}', r'\label{tab:sdss_results}')
    sdss = sdss.replace('\n'.join(body), '\n'.join(panel_bodies[2]))
    sdss = sdss.replace(
        'Image denotes a rendered spectrum; C denotes catalog text.\n'
        'Spectrum specialists are compared with\n'
        'the Image-only SpectraVLM rows. LAMOST uses the common 12,565-object\n'
        'catalog-matched subset of its 13,002-object spectrum-only test.',
        'Image denotes a rendered spectrum. SpectraVLM uses spectral input only.\n'
        'SDSS objects are excluded from classification and redshift fine-tuning.')
    sdss = sdss.replace("redshift metrics use each model's correctly classified galaxies",
                        "redshift metrics use correctly classified galaxies")
    (OUTPUT / 'sdss_results.tex').write_text(sdss)
    artifact = {
        "date": "2026-11-25", "scope": "DESI/LAMOST model comparison; SDSS reports SpectraVLM task transfer only",
        "source": str(computed.relative_to(PROJECT)),
        "run": "multisurvey_v2_all_epoch3", "checkpoint_step": 2703,
        "scoring": "Direct output; redshift metrics conditional on correct classification and valid numerical redshift; classification on all test objects",
        "conditioned_metrics_sha256": sha256(computed),
        "rows": [row for row in records if row['survey'] != 'SDSS'],
        "external_rows": [row for row in records if row['survey'] == 'SDSS'],
        "pending_baselines": [] if baseline else ["Qwen3.5-9B base", "AstroCLIP + heads", "AION + heads"],
        'baseline_results_sha256': sha256(baseline_path) if baseline else None,
        'conditions_outside_current_design': [{'survey': 'SDSS', 'input': 'Image + C'}, {'survey': 'SDSS', 'input': 'C'}],
        "observations_predictions_and_labels_modified": False,
    }
    (OUTPUT / "main_results_table_data.json").write_text(json.dumps(artifact, indent=2) + "\n")
    print('Built main_results.tex and sdss_results.tex;', len(artifact['rows']),
          'main rows;', len(artifact['external_rows']), 'appendix rows.')


if __name__ == "__main__":
    main()
