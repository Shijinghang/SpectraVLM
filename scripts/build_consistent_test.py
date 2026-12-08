#!/usr/bin/env python3
"""Apply the agreed catalog-consistency cut without changing any target label."""
import copy
import math
from collections import Counter
from PIL import Image
from astropy.io import fits
from project_utils import ROOT,read,write,sha

OLD=ROOT/'data/test/native_v1'
NEW=ROOT/'data/test/consistent_v1'
AUDIT=ROOT/'results/test_consistency_v1'


def consistent(z,rr,threshold=.01):
    return math.isfinite(z) and math.isfinite(rr) and z>0 and abs(z-rr)/(1+z)<=threshold


def main():
    base=read(ROOT/'configs/label_selection_final.json')
    policy=copy.deepcopy(base)
    policy.update(version='desi_dr1_consistent_v1',status='user_agreed_2026_10_17',
        parent_policy='configs/label_selection_final.json',parent_sha256=sha(ROOT/'configs/label_selection_final.json'))
    policy['qso']['catalog_redshift_agreement']={
        'columns':['Z','Z_RR'],'same_catalog_record':True,'maximum_abs_difference_over_1_plus_Z':.01,
        'require_finite_values':True,'missing_record':'exclude_unverifiable_auto_reference',
        'label_action':'Retain original published/catalog reference verbatim. Never substitute Z_RR.',
        'origin':'Project consistency selection, not an official DESI requirement',
        'reference_exception':{'source':'DESI_HIGHZ_YANG2023_VI','treatment':'Separate published-VI reference cohort; report separately'}}
    policy_path = AUDIT/'label_selection_consistent_v1.json'
    write(policy_path,policy)
    original=read(OLD/'final_spectrum/test_labels.json')
    cats={r['target_id']:r for r in read(ROOT/'results/test_quality_v2/catalog_audit.json')}
    ledger=[];excluded=set();vi_ids=set()
    catalog=ROOT/'data/catalogs/raw/desi_dr1_qso/QSO_cat_iron_cumulative_v0.fits'
    assert sha(catalog)==read(ROOT/'results/test_quality_v2/audit.json')['source_catalog_sha256']
    with fits.open(catalog,memmap=True) as h:
        for label in original:
            tid=label['target_id']
            if label['class']!='QSO':continue
            if label['reference_source']=='DESI_HIGHZ_YANG2023_VI':
                vi_ids.add(tid);ledger.append(dict(target_id=tid,status='published_vi_separate_reference',original_label=label));continue
            c=cats.get(tid)
            if c is None:
                excluded.add(tid);ledger.append(dict(target_id=tid,status='excluded_missing_catalog_record',original_label=label));continue
            r=h[1].data[c['source_row']]
            assert int(r['TARGETID'])==tid and float(r['Z'])==c['Z'] and float(r['Z_RR'])==c['Z_RR']
            passed=consistent(c['Z'],c['Z_RR'])
            if not passed:excluded.add(tid)
            ledger.append(dict(target_id=tid,source_row=c['source_row'],Z=c['Z'],Z_RR=c['Z_RR'],
                normalized_difference=abs(c['Z']-c['Z_RR'])/(1+c['Z']),
                status='retained_catalog_consistent' if passed else 'excluded_catalog_disagreement',original_label=label))
    labels=[r for r in original if r['target_id'] not in excluded]
    keep={r['target_id'] for r in labels};high={r['target_id'] for r in labels if r['class']=='QSO' and r['redshift']>4}
    assert len(keep)==len(labels)
    repairs={r['target_id']:r for r in read(ROOT/'results/test_quality_v2/pixel_repairs.json') if r['target_id'] in keep}
    write(AUDIT/'selection.json',ledger)
    write(NEW/'excluded.json',[r for r in ledger if r['target_id'] in excluded])
    hashes={};outputs={}
    for mode in ['spectrum','joint','catalog_only']:
        src=OLD/f'final_{mode}';source_report=read(src/'report.json')
        for f,digest in source_report['file_sha256'].items():assert sha(src/f)==digest
        assert read(src/'test_labels.json')==original
        before=read(src/'test_joint.json');rows=copy.deepcopy([r for r in before if r['target_id'] in keep])
        for r in rows:
            if r.get('image') and r['target_id'] in repairs:
                p=repairs[r['target_id']];assert r['image']==p['old_image'];r['image']=p['new_image']
        assert {r['target_id'] for r in rows}==keep
        for name,ids in [(f'final_{mode}',keep),(f'highz_{mode}',high)]:
            dest=NEW/name;rr=[r for r in rows if r['target_id'] in ids];ll=[r for r in labels if r['target_id'] in ids]
            manifest=[]
            for r in rr:
                if not r.get('image'):continue
                path=ROOT/r['image']
                if r['image'] not in hashes:
                    digest=sha(path);assert digest==path.stem
                    with Image.open(path) as im:assert im.size==(1536,512);im.verify()
                    hashes[r['image']]=digest
                manifest.append(dict(target_id=r['target_id'],image=r['image'],sha256=hashes[r['image']]))
            write(dest/'test_joint.json',rr);write(dest/'test_labels.json',ll);write(dest/'image_manifest.json',manifest)
            write(dest/'provenance.json',dict(source=str(src.relative_to(ROOT)),source_report_sha256=sha(src/'report.json'),
                policy=str(policy_path.relative_to(ROOT)),policy_sha256=sha(policy_path),catalog_sha256=sha(catalog),
                selection='results/test_consistency_v1/selection.json',selection_sha256=sha(AUDIT/'selection.json'),
                pixel_repairs='results/test_quality_v2/pixel_repairs.json',pixel_repairs_sha256=sha(ROOT/'results/test_quality_v2/pixel_repairs.json'),
                build_script_sha256=sha(__file__),labels_unchanged=True,prompts_unchanged=True,predictions_used=False))
            report=dict(complete=True,dataset_version='consistent_v1',objects=len(ll),
                class_counts=dict(Counter(r['class'] for r in ll)),input_modality=source_report['input_modality'],
                render_policy=source_report['render_policy'],x_margin_fraction=.02,
                pixel_quality_policy='negligible_weight_extreme_v1',
                automatic_reference_objects=sum(r['target_id'] not in vi_ids for r in ll),
                published_vi_objects=sum(r['target_id'] in vi_ids for r in ll),
                file_sha256={f:sha(dest/f) for f in ['test_joint.json','test_labels.json','image_manifest.json','provenance.json']})
            write(dest/'report.json',report);outputs[name]=len(ll)
    for split in ['train','val']:
        assert not keep & {r['target_id'] for r in read(ROOT/f'data/train/full_v2/{split}.json')}
    for mode in ['spectrum','joint','catalog_only']:
        d=NEW/f'final_{mode}';assert read(d/'test_labels.json')==labels
        for f,digest in read(d/'report.json')['file_sha256'].items():assert sha(d/f)==digest
    stats=dict(passed=True,original_objects=len(original),retained_objects=len(labels),excluded=len(excluded),
               class_counts=dict(Counter(r['class'] for r in labels)),labels_changed=0,train_val_overlap=0,
               published_vi_objects=len(vi_ids),automatic_reference_objects=len(keep-vi_ids),
               z_gt_4=len(high),z_ge_5=sum(r['class']=='QSO' and r['redshift']>=5 for r in labels),
               repaired_images=len(repairs),repaired_pixels=sum(len(r['pixels']) for r in repairs.values()),
               outputs=outputs,images_verified=len(hashes),policy_sha256=sha(policy_path),selection_sha256=sha(AUDIT/'selection.json'))
    write(NEW/'verification.json',stats);write(AUDIT/'verification.json',stats)
    print(stats)


if __name__=='__main__':main()
