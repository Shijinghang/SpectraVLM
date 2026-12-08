#!/usr/bin/env python3
"""Score strict JSON predictions, verify with sklearn, and export scientific plots."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score,confusion_matrix,f1_score,mean_absolute_error,mean_squared_error,r2_score
from project_utils import read,write,sha,ROOT
from spectral_llm.evaluation.answers import parse
from spectral_llm.evaluation.metrics import regression

CLASSES=('STAR','GALAXY','QSO')


def redshift_eligible(label):
    # Final paired datasets store STAR/null instead of a redundant eligibility flag.
    eligible=label.get('redshift_eligible',label['class'] in ('GALAXY','QSO'))
    if eligible:
        assert label['class'] in ('GALAXY','QSO')
        assert isinstance(label['redshift'],(int,float)) and np.isfinite(label['redshift'])
    return eligible


def main(out):
    protocol=read(out/'protocol.json');data=Path(protocol['data_directory'])
    assert read(out/'status.json')['state']=='completed'
    for p,h in protocol['file_sha256'].items():assert sha(data/p)==h,p
    for p,h in protocol['implementation_sha256'].items():assert sha(ROOT/p)==h,p
    for p,h in protocol['checkpoint_sha256'].items():assert sha(Path(protocol['checkpoint'])/p)==h,p
    inputs=read(data/'test_joint.json');limit=protocol['limit']
    if limit:inputs=[inputs[i*len(inputs)//limit] for i in range(limit)]
    rows=[json.loads(s) for s in (out/'predictions.jsonl').read_text().splitlines()]
    assert len(rows)==len(inputs) and {r['sample_id'] for r in rows}=={r['sample_id'] for r in inputs}
    labels={r['target_id']:r for r in read(data/'test_labels.json')}
    direct=protocol['config'].get('direct_prediction',False)
    schema_mode=protocol['config'].get('output_schema', 'direct' if direct else 'evidence_reason')
    answers={r['target_id']:parse(r['generated'],output_schema=schema_mode) for r in rows}
    truth=[labels[r['target_id']]['class'] for r in rows]
    pred=[answers[r['target_id']]['class'] or 'INVALID' for r in rows]
    mat=np.zeros((3,4),dtype=int)
    for t,p in zip(truth,pred):mat[CLASSES.index(t),(*CLASSES,'INVALID').index(p)]+=1
    by_class={}
    for i,c in enumerate(CLASSES):
        tp=int(mat[i,i]);n=int(mat[i].sum());positives=int(mat[:,i].sum())
        precision=tp/positives if positives else 0;recall=tp/n if n else 0
        by_class[c]={'support':n,'precision':precision,'recall':recall,
                     'f1':2*precision*recall/(precision+recall) if precision+recall else 0}
    classification={'n':len(rows),'accuracy':float(np.trace(mat)/len(rows)),
        'macro_f1':sum(v['f1'] for v in by_class.values())/3,'unparsed':int(mat[:,3].sum()),
        'coverage':float(1-mat[:,3].sum()/len(rows)),'by_class':by_class,
        'confusion':{c:{p:int(mat[i,j]) for j,p in enumerate((*CLASSES,'INVALID'))} for i,c in enumerate(CLASSES)}}
    groups={}
    pairs_by_group={}
    for group in ('ALL','GALAXY','QSO'):
        pairs=[(labels[r['target_id']]['redshift'],answers[r['target_id']]['redshift']) for r in rows
               if redshift_eligible(labels[r['target_id']]) and (group=='ALL' or labels[r['target_id']]['class']==group)]
        pairs_by_group[group]=pairs;groups[group]=regression(pairs)
    qso=[r['target_id'] for r in rows if labels[r['target_id']]['class']=='QSO']
    success=sum(answers[t]['class']=='QSO' and answers[t]['redshift'] is not None
        and abs(answers[t]['redshift']-labels[t]['redshift'])/(1+labels[t]['redshift'])<=.01 for t in qso)
    metrics={'classification':classification,'redshift':groups['ALL'],
        'redshift_by_class':{k:groups[k] for k in ('GALAXY','QSO')},
        'qso_class_and_redshift_success_0_01':success/len(qso) if qso else None,
        'output':{'total':len(rows),'json_valid':sum(a['json_valid'] for a in answers.values()),
                  'schema_valid':sum(a['schema_valid'] for a in answers.values()),
                  'truncated':sum(r['token_limit_reached'] for r in rows)}}
    write(out/'metrics.json',metrics)
    # Independent calculation: all invalid classes count as errors, all missing
    # redshifts stay in coverage/success denominators, regression uses numeric outputs.
    assert np.isclose(accuracy_score(truth,pred),classification['accuracy'])
    assert np.isclose(f1_score(truth,pred,labels=list(CLASSES),average='macro',zero_division=0),classification['macro_f1'])
    assert confusion_matrix(truth,pred,labels=[*CLASSES,'INVALID'])[:3].tolist()==mat.tolist()
    for group,pairs in pairs_by_group.items():
        g=groups[group];valid=[(t,p) for t,p in pairs if p is not None]
        assert (g['eligible'],g['valid'],g['missing'])==(len(pairs),len(valid),len(pairs)-len(valid))
        if not valid:continue
        t,p=np.array(valid).T
        for key,value in [('mae',mean_absolute_error(t,p)),('mse',mean_squared_error(t,p)),
                          ('rmse',np.sqrt(mean_squared_error(t,p)))]:assert np.isclose(g[key],value)
        if len(t)>1 and np.var(t)>0:assert np.isclose(g['r2'],r2_score(t,p))
        for threshold in (.003,.01,.05,.15):
            assert np.isclose(g[f'success_abs_dz_le_{threshold}_all'],np.sum(np.abs(p-t)/(1+t)<=threshold)/len(pairs))
    provenance={'passed':True,'prediction_edits':0,'predictions_sha256':sha(out/'predictions.jsonl'),
         'metrics_sha256':sha(out/'metrics.json'),'parser_sha256':sha(ROOT/'code/spectral_llm/spectral_llm/evaluation/answers.py'),
         'checks':['Frozen input, label, checkpoint and implementation hashes','Complete unique object coverage',
                   'Independent sklearn accuracy, macro F1, confusion and regression metrics',
                   'No conditioning regression on correct classification','Strict complete JSON; invalid outputs retained']}
    write(out/'verification.json',provenance)
    prompt_description={
        'direct':'Direct classification/redshift JSON; evidence and reason not requested.',
        'evidence':'Classification/redshift JSON with evidence; reason not requested.',
        'evidence_reason':'Classification/redshift JSON with evidence and reason.'}[schema_mode]
    lines=['# '+protocol['model_name'],'',f"Test objects: {len(rows):,}. {prompt_description}",'',
        f"Accuracy: {classification['accuracy']:.4%}; macro F1: {classification['macro_f1']:.6f}.",'',
        '| True / predicted | STAR | GALAXY | QSO | INVALID |','|---|---:|---:|---:|---:|']
    for i,c in enumerate(CLASSES):lines.append('| '+c+' | '+' | '.join(str(v) for v in mat[i])+' |')
    lines+=['','| Redshift group | Valid / eligible | MAE | MSE | RMSE | R2 | Normalized error <= 0.01 |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for c,g in groups.items():
        values=[f"{g['valid']}/{g['eligible']}",*[f'{g[k]:.6g}' if g[k] is not None else 'NA' for k in ('mae','mse','rmse','r2')],
                f"{g['success_abs_dz_le_0.01_all']:.4%}" if g['eligible'] else 'NA']
        lines.append('| '+c+' | '+' | '.join(values)+' |')
    lines+=['',f"Output checks: `{json.dumps(metrics['output'])}`.",'',
       'Normalized redshift error = abs(z_pred - z_ref)/(1 + z_ref). Numeric regression metrics use all valid extragalactic predictions, regardless of predicted class. Missing/invalid outputs remain in coverage and threshold-success denominators. No clipping or outlier removal. These metrics do not certify explanation correctness.',
       '', 'See the dataset provenance for original labels and images. Do not compare different model, data or prompt conditions as an isolated ablation.','',
       '[Confusion matrix](confusion_matrix.png) · [Redshift scatter](redshift_scatter.png)','']
    (out/'report.md').write_text('\n'.join(lines))
    plot(out,protocol,mat,pairs_by_group,groups,classification)
    print(json.dumps(metrics),flush=True)


def plot(out,protocol,mat,pairs_by_group,groups,classification):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(6.5,4.8));ax.imshow(mat,cmap='Blues')
    ax.set(xticks=range(4),xticklabels=[*CLASSES,'INVALID'],yticks=range(3),yticklabels=CLASSES,
           xlabel='Predicted class',ylabel='Reference class',title=f"Accuracy {classification['accuracy']:.2%} | n={classification['n']:,}")
    for i in range(3):
        for j in range(4):ax.text(j,i,str(mat[i,j]),ha='center',va='center',color='white' if mat[i,j]>.5*mat.max() else '#222222')
    fig.tight_layout();fig.savefig(out/'confusion_matrix.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,6))
    for ax,group in zip(axes,('GALAXY','QSO')):
        g=groups[group];pairs=[(t,p) for t,p in pairs_by_group[group] if p is not None]
        if not pairs:ax.text(.5,.5,'No numerical predictions',ha='center');continue
        t,p=np.array(pairs).T;bad=np.abs(p-t)/(1+t)>.15
        ax.scatter(t[~bad],p[~bad],s=9,alpha=.3,c='#326B9B',linewidths=0,rasterized=True)
        ax.scatter(t[bad],p[bad],s=17,alpha=.7,c='#B77818',marker='x',linewidths=.7,rasterized=True)
        low=min(0.,float(min(t.min(),p.min())));high=float(max(t.max(),p.max()));pad=max(.02,.035*(high-low))
        bounds=(low-pad,high+pad);ax.plot(bounds,bounds,'--',color='#333333',lw=1)
        ax.set(xlim=bounds,ylim=bounds,xlabel='Reference redshift',ylabel='Predicted redshift',
           title=f"{group} | n={g['eligible']:,}, missing={g['missing']}\nMAE={g['mae']:.4f}, MSE={g['mse']:.4f}, R²={g['r2']:.4f}")
        ax.set_aspect('equal');ax.grid(alpha=.15)
    fig.suptitle(protocol['model_name'],fontsize=14)
    fig.text(.5,.035,'All numerical predictions shown; independent axis ranges. Orange crosses: normalized redshift error > 0.15.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.09,1,.94))
    for suffix in ('png','pdf'):fig.savefig(out/f'redshift_scatter.{suffix}',dpi=200)
    plt.close(fig)
    write(out/'plot_provenance.json',{'predictions_sha256':sha(out/'predictions.jsonl'),'outliers_removed':False,
          'artifacts_sha256':{p.name:sha(p) for p in (out/'confusion_matrix.png',out/'redshift_scatter.png',out/'redshift_scatter.pdf')}})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--evaluation',type=Path,required=True)
    main(p.parse_args().evaluation.resolve())
