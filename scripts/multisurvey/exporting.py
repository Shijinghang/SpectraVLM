"""Single training export, frozen test interfaces and inspectable composition."""
from collections import Counter, defaultdict
import copy
import json
from pathlib import Path
import random
import numpy as np
from project_utils import ROOT, read, write, sha
import build_catalog_qa as catalog_base
from .common import CFG, GEN, TRAIN, TEST, RUN, images, stable, student_system
from .qa import strict_json


def save_test(name,objects,modality='spectrum',observations=None):
    rows=[];labels=[]
    for obj in objects:
        obs=(observations or {}).get(int(obj['source_id'])) if observations else None
        if modality!='spectrum' and not (obs and obs['usable']):continue
        prompt='Identify the object class and estimate its '+('photometric redshift.' if modality=='catalog_only' else 'redshift.')
        if modality!='spectrum':prompt=catalog_base.catalog_text(obs)+'\n\n'+prompt
        rows.append({'sample_id':obj['target_id']+':'+modality,'target_id':obj['target_id'],'task_type':'joint',
                     'image':None if modality=='catalog_only' else obj['image'],
                     'messages':[{'role':'system','content':student_system(False,modality)}, {'role':'user','content':prompt}]})
        labels.append({'target_id':obj['target_id'],'class':obj['class'],'redshift':obj['redshift'],
                       'reference_source':obj['reference_source'],
                       'source_z':obj.get('source_z'),'redshift_column':obj.get('redshift_column','Z')})
    destination=TEST/name;write(destination/'test_joint.json',rows);write(destination/'test_labels.json',labels)
    manifest=[{'target_id':r['target_id'],'image':r['image'],'sha256':Path(r['image']).stem} for r in rows if r['image']]
    write(destination/'image_manifest.json',manifest)
    used={r['target_id'] for r in rows}
    sources=[{k:r[k] for k in ['target_id','source_id','survey','ra','dec','reference_source','fits','fits_sha256','url']}
             for r in objects if r['target_id'] in used]
    write(destination/'source_manifest.json',sources)
    write(destination/'report.json',{'complete':True,'passed':True,'objects':len(rows),'input_modality':modality,
          'render_policy':CFG['render_policy'],'file_sha256':{n:sha(destination/n) for n in ['test_joint.json','test_labels.json','image_manifest.json','source_manifest.json']}})


def tests():
    lamost=[r for r in read(GEN/'acquisition/LAMOST.json') if r['success'] and r['split']=='test']
    sdss=[r for r in read(GEN/'acquisition/SDSS.json') if r['success']]
    observations={int(r['target_id']):r for r in read(GEN/'catalog/observations.json')}
    save_test('lamost_spectrum',lamost);save_test('sdss_spectrum',sdss)
    paired=[r for r in lamost if observations.get(int(r['source_id']),{}).get('usable')]
    for mode in ('spectrum','joint','catalog_only'):save_test('lamost_paired_'+mode,paired,mode,observations)
    write(TEST/'comparison_manifest.json',{'render_policy':CFG['render_policy'],
          'LAMOST_objects':len(lamost),'SDSS_objects':len(sdss),'LAMOST_paired_catalog_objects':len(paired),
          'paired_ids_sha256':stable([r['target_id'] for r in paired]),
          'sdss_scope':'No classification/redshift SDSS training; changing-look auxiliary data include other disjoint SDSS objects.'})


def audit_positions():
    from scipy.spatial import cKDTree
    from .acquisition import xyz,existing_positions
    records=read(GEN/'selection/lamost.json')+read(GEN/'selection/sdss.json')
    positions=xyz(np.array([r['ra'] for r in records]),np.array([r['dec'] for r in records]))
    pairs=cKDTree(positions).query_pairs(2*np.sin(np.radians(1/3600)/2))
    conflicts=[{'left':records[a]['target_id'],'right':records[b]['target_id'],
                'splits':[records[a]['split'],records[b]['split']]} for a,b in pairs
               if records[a]['split']!=records[b]['split']]
    assert not conflicts,f'New cross-split positional matches: {conflicts[:3]}'
    gaia={}
    for r in records:
        key=str(r.get('gaia_source_id',''))
        if key.isdigit() and int(key)>0:
            assert key not in gaia or gaia[key]==r['split'],'New Gaia identity crosses splits'
            gaia[key]=r['split']
    prior=existing_positions();old=xyz(np.array([r['ra'] for r in prior]),np.array([r['dec'] for r in prior]))
    nearest,_=cKDTree(old).query(positions,workers=4)
    assert np.all(nearest>2*np.sin(np.radians(CFG['exclusion_arcsec']/3600)/2))
    write(GEN/'selection/split_verification.json',{'passed':True,'new_objects':len(records),
          'cross_split_matches_within_1_arcsec':0,'new_gaia_id_crossings':0,'existing_exclusion_arcsec':CFG['exclusion_arcsec']})


def build():
    assert read(GEN/'qa/quality_report.json')['complete']
    audit_positions()
    rows=read(GEN/'qa/accepted_rows.json');merged={'train':[],'val':[]};seen={};dedup=[]
    # Resolve class metadata for redshift-only rows without leaking it into prompts.
    classes={}
    for name in ('original','direct'):
        p=ROOT/f'data/provenance/selection/{name}/selected_labels.json'
        if p.exists():classes.update({str(r['target_id']):r['class'] for r in read(p)})
    classes.update({str(r['target_id']):strict_json(r['messages'][-1]['content'])['class'] for r in rows
             if 'class' in strict_json(r['messages'][-1]['content'])}
    )
    for row in rows:
        r=copy.deepcopy(row);split='train' if r['split']=='train' else 'val';r['split']=split
        r.setdefault('group_id',r['target_id']);r.setdefault('input_modality','spectrum')
        target=strict_json(r['messages'][-1]['content']);assert isinstance(target,dict)
        cls=classes.get(str(r['target_id']),'QSO' if r['task_type'] in ('bal','changing_look_Hbeta') else None)
        assert cls in ('STAR','GALAXY','QSO'),r['sample_id']
        r['provenance']=r.get('provenance',{});r['provenance'].update(dataset_version=CFG['version'],
            render_policy=CFG['render_policy'],reference_class=cls)
        digest=stable([images(r),r['messages']])
        sid=r['sample_id']
        if sid in seen:
            assert seen[sid]==digest,'Conflicting duplicate sample_id';dedup.append(sid);continue
        seen[sid]=digest;merged[split].append(r)
    groups={s:{str(r['group_id']) for r in rr} for s,rr in merged.items()}
    ids={s:{str(r['target_id']) for r in rr} for s,rr in merged.items()}
    assert not groups['train']&groups['val'] and not ids['train']&ids['val']
    test_ids=set();test_images=set()
    for p in TEST.glob('*/test_joint.json'):
        for r in read(p):test_ids.add(str(r['target_id']));test_images.update(images(r))
    for r in read(TEST/'extensions/extension_test_inputs.json'):
        test_ids.add(str(r['target_id']));test_images.update(images(r))
    assert not (ids['train']|ids['val'])&test_ids,'Train/test object intersection'
    image_sets={s:{p for r in rr for p in images(r)} for s,rr in merged.items()}
    assert not image_sets['train']&image_sets['val']
    assert not (image_sets['train']|image_sets['val'])&test_images
    from PIL import Image
    used=sorted(image_sets['train']|image_sets['val'])
    for image in used:
        assert sha(ROOT/image)==Path(image).stem
        with Image.open(ROOT/image) as im:assert im.size==(1536,512);im.verify()
    provenance={'parent':CFG['source_train'],'parent_sha256':sha(ROOT/CFG['source_train']/'report.json'),
                'generation_report_sha256':sha(GEN/'qa/quality_report.json'),
                'selection_sha256':{n:sha(GEN/f'selection/{n}.json') for n in ['lamost','sdss']},
                'configuration_sha256':sha(ROOT/'configs/multisurvey_v1.json'),'manual_answer_edits':0,
                'duplicate_sample_ids_removed':dedup}
    for split,rr in merged.items():write(TRAIN/f'{split}.json',rr)
    from .common import jsonl
    image_sources={}
    for item in jsonl(GEN/'render/image_map.jsonl'):
        src=item['source'];epoch=item.get('epoch','single')
        if item['kind']=='cl_pair':
            identity=src['sdss_fits'] if epoch=='A' else src['npz']+':B_flux'
        elif 'store' in src:identity=src['store']+':'+str(src['target_id'])
        else:identity=src.get('fits',src.get('npz'))
        image_sources[item['image']]={'source':src,'source_identity':identity,'epoch':epoch}
    for item in read(GEN/'acquisition/LAMOST.json'):
        if item['success']:image_sources[item['image']]={'source':{'fits':item['fits'],'sha256':item['fits_sha256']},'source_identity':item['fits'],'epoch':'single'}
    assert set(used)<=set(image_sources)
    write(TRAIN/'image_manifest.json',[{'image':p,'sha256':Path(p).stem,**image_sources[p]} for p in used])
    write(TRAIN/'provenance.json',provenance)
    composition=[];distributions={}
    for split,rr in merged.items():
        count=Counter()
        for r in rr:
            key=(r['survey'],split,r['provenance']['reference_class'],r['input_modality'],r['task_type'],r['answer_style'])
            count[key]+=1
        for key,n in sorted(count.items()):composition.append(dict(zip(['survey','split','class','modality','task','answer_style'],key),qa_rows=n))
        z=[strict_json(r['messages'][-1]['content']).get('redshift') for r in rr]
        z=[x for x in z if type(x) in (int,float) and np.isfinite(x)]
        distributions[split]={'redshift_qa_rows':len(z),'redshift_histogram_edges':[0,.5,1,2,3,4,5,6,8],
            'redshift_histogram':np.histogram(z,bins=[0,.5,1,2,3,4,5,6,8])[0].tolist(),
            'unique_objects':len(ids[split]),'unique_groups':len(groups[split]),'unique_images':len(image_sets[split]),
            'unique_input_spectra':len({image_sources[p]['source_identity'] for p in image_sets[split]})}
        object_z={str(r['target_id']):strict_json(r['messages'][-1]['content']).get('redshift') for r in rr
                  if type(strict_json(r['messages'][-1]['content']).get('redshift')) in (int,float)}
        distributions[split]['redshift_unique_objects']=len(object_z)
        distributions[split]['redshift_unique_object_histogram']=np.histogram(list(object_z.values()),bins=[0,.5,1,2,3,4,5,6,8])[0].tolist()
    write(TRAIN/'composition.json',{'counts':composition,'distributions':distributions,
          'catalog_missingness':read(GEN/'catalog/normalization_report.json')})
    files=['train.json','val.json','image_manifest.json','provenance.json','composition.json']
    report={'complete':True,'passed':True,'training_rows':len(merged['train']),'validation_rows':len(merged['val']),
            'render_policy':CFG['render_policy'],'unique_objects':{s:len(ids[s]) for s in ids},
            'counts':{s:dict(Counter(r['task_type']+':'+r['input_modality'] for r in rr)) for s,rr in merged.items()},
            'train_validation_overlap':0,'train_test_overlap':0,'image_split_overlap':0,
            'file_sha256':{n:sha(TRAIN/n) for n in files}}
    write(TRAIN/'report.json',report)
    lines=['# 最终多巡天训练数据','','所有数量为实际质检通过结果；QA行数不等于独立天体数。',
           '',f'训练QA：{report["training_rows"]:,}；验证QA：{report["validation_rows"]:,}。','',
           '| 巡天 | 划分 | 类别 | 输入 | 任务 | 回答 | QA条数 |','|---|---|---|---|---|---|---:|']
    for item in composition:lines.append('| '+' | '.join(str(item[k]) for k in ['survey','split','class','modality','task','answer_style','qa_rows'])+' |')
    lines += ['', '## 对象与光谱数量','',json.dumps(distributions,ensure_ascii=False,indent=2),
              '', '图像使用原生采样、原流量、σ=1.2 Å平滑、2%横轴留白，无箭头。',
              '标签来自冻结参考；教师答案未人工改写，质检不保证每条科学解释零错误。']
    (TRAIN/'composition.md').write_text('\n'.join(lines)+'\n')
    write(TRAIN/'verification.json',{'passed':True,'objects_disjoint':True,'images_disjoint':True,
          'image_count':len(used),'all_images_sha256_and_dimensions_checked':True,
          'all_assistant_messages_json_objects':all(isinstance(strict_json(m['content']),dict) for rr in merged.values() for r in rr for m in r['messages'] if m['role']=='assistant')})
    showcase(merged['train'])


def showcase(rows):
    selected=[]
    for cls in ('STAR','GALAXY','QSO'):
        for mode in ('spectrum','joint','catalog_only'):
            group=[r for r in rows if r['survey']=='LAMOST' and r['provenance']['reference_class']==cls and r['input_modality']==mode and r['answer_style']=='explanation']
            if group:selected.append(sorted(group,key=lambda r:r['sample_id'])[0])
    for task in ('bal','changing_look_Hbeta'):
        selected+=sorted([r for r in rows if r['task_type']==task],key=lambda r:r['sample_id'])[:2]
    lines=['# 未经人工改写的训练样例','','按类别、模态和任务固定抽取，不按答案好坏挑选。','']
    import os
    for row in selected:
        lines += ['## '+row['sample_id'],'']
        for p in images(row):lines += [f'![spectrum]({os.path.relpath(ROOT/p,TRAIN)})','']
        for m in row['messages']:
            if m['role']=='system':continue
            lines += [m['role'],'','```'+('json' if m['role']=='assistant' else 'text'),m['content'],'```','']
    (TRAIN/'showcase.md').write_text('\n'.join(lines)+'\n')
