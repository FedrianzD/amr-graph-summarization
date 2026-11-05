"""Add uniform fixed-checkpoint cleanup ROUGE to every recorded validation experiment.

No training, label/cohort changes, decoder changes or test evaluation. E001-E007
need inference only because their original per-document predictions were not kept.
"""
import ast
from datetime import datetime, timezone
import gzip
import json
import math
from pathlib import Path
import re
import shutil
import sys
import time
from importlib.metadata import version

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'codex/audits'))
import postprocess_full_cohort_lead_bias as cleaner
from report_experiment_runtimes import RUNS, duration

OUTPUT=ROOT/'runs/all-experiment-cleanup'
BUNDLE=ROOT/'artifacts/E022/inputs'
SOURCE=ROOT/'data/liputan6/source/Liputan6/liputan6/liputan6_data/canonical/dev'
METRICS=cleaner.METRICS
read,sha256,require=cleaner.read,cleaner.sha256,cleaner.require
NEW_RUNS={
 'E056':('runs/full-cohort-lead-bias/E056-dataset-labels','E024 + dataset-provided extractive labels'),
 'E057':('runs/full-cohort-lead-bias/E057-late-position','E024 + fixed position after GCN'),
 'E058':('runs/full-cohort-lead-bias/E058-no-position','E024 + no explicit position encoding'),
 'E059':('runs/full-cohort-lead-bias/position-followup/E059-learned-late-position','E057 + jointly trainable late position vectors'),
 'E060':('runs/full-cohort-lead-bias/position-followup/E060-position-dropout30','E024 + training-only 30% document position-block dropout')}
EXPECTED_LABELS=({f'E{i:03d}' for i in (*range(1,11),*range(16,37),*range(56,61))} |
                 {'E024 WLK h2','E024 REMATCH no VerbAtlas','E024 decoding pilot','E024 SMATCH decoding pilot','LEAD-2'})


def write(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')


def label_of(cell):
    match=re.match(r'^\[([^\]]+)\]',cell.strip())
    return match.group(1) if match else cell.strip()


def update_overview(text,results,extra):
    lines=text.splitlines(keepends=True)
    start=next(i for i,line in enumerate(lines) if line.startswith('| Experiment | Changes from parent |'))
    end=start+1
    while end<len(lines) and lines[end].startswith('|'):end+=1
    old=[line.strip().split('|')[1:-1] for line in lines[start+2:end]]
    old=[[value.strip() for value in row] for row in old]
    present={label_of(row[0]) for row in old}
    old += [row for label,row in extra.items() if label not in present]
    table=['| Experiment | Changes from parent | Status | Raw R1 | Raw R2 | Raw RL | Clean R1 | Clean R2 | Clean RL | Train + dev time |\n',
           '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |\n']
    for row in old:
        require(len(row) in (7,10),'Unexpected overview table layout')
        label=label_of(row[0]);result=results.get(label)
        core=row[:6];elapsed=row[-1]
        cleaned=['—']*3
        if result and result['status']=='completed':
            cleaned=[f'{100*result["cleaned"][key]:.4f}' for key in ('rouge1_f1','rouge2_f1','rougeL_f1')]
            if any(value=='—' for value in core[3:6]) and 'raw' in result:
                core[3:6]=[f'{100*result["raw"][key]:.4f}' for key in ('rouge1_f1','rouge2_f1','rougeL_f1')]
                core[2]='Completed'
                elapsed=result.get('training_time',elapsed)
        table.append('| '+' | '.join(core+cleaned+[elapsed])+' |\n')
    return ''.join(lines[:start]+table+lines[end:])


def legacy_model(folder,device):
    config=read(folder/'config.json')
    notebook=read(folder/'train_gcn.source.ipynb')
    text=''.join(next(c for c in notebook['cells'] if c.get('id')=='model-evaluation')['source'])
    tree=ast.parse(text)
    nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in ('SentenceScorer','select_sentences')]
    require(len(nodes)==2,'Missing frozen legacy model/decoder definitions')
    scope={'torch':torch,'nn':nn,'F':F,'GCNConv':GCNConv,'math':math}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(folder/'train_gcn.source.ipynb'),'exec'),scope)
    checkpoint=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
    require(checkpoint['config']==config,'Legacy checkpoint/config mismatch')
    model=scope['SentenceScorer'](**config['model'])
    model.load_state_dict(checkpoint['state_dict'],strict=True)
    model.to(device).eval()
    return model,scope['select_sentences']


def catalog():
    entries={}
    def add(label,folder,summary_name='training_summary.json',branch=None,summary_metrics=None):
        summary_path=folder/summary_name
        if not summary_path.is_file():return
        saved=read(summary_path)
        if saved.get('status')!='completed':return
        config_path=folder/'config.json'
        manifest=folder/'split_manifest.json'
        if not manifest.exists():
            manifest=ROOT/'runs/full-cohort-lead-bias/split_manifest.json'
        expected=summary_metrics or saved['dev_metrics']
        prediction=folder/'dev_predictions.jsonl'
        if branch:prediction=folder/'predictions.jsonl'
        runtime=read(folder/'training_resources.json').get('elapsed_seconds') if (folder/'training_resources.json').exists() else saved.get('elapsed_seconds')
        entries[label]={'folder':folder,'summary_path':summary_path,'manifest':manifest,'prediction':prediction,'branch':branch,
            'expected':{k:expected[k] for k in ('rouge1_f1','rouge2_f1','rougeL_f1')},
            'documents':saved.get('documents',expected.get('documents',10972)),
            'train_documents':read(config_path).get('train_documents') if config_path.exists() else None,
            'training_time':duration(runtime) if runtime is not None else '—'}
    for label,name in RUNS.items():add(label,ROOT/'runs'/name)
    add('E024 WLK h2',ROOT/'runs/E024/wlk-h2-s42')
    add('E024 REMATCH no VerbAtlas',ROOT/'runs/E024/rematch-s42')
    for label,(folder,description) in NEW_RUNS.items():add(label,ROOT/folder,'summary.json')
    for label,folder,branch in (
        ('E024 decoding pilot','e024_paper_selector_dev','paper_style'),
        ('E024 SMATCH decoding pilot','e024_smatch_selector_dev','smatch_style')):
        path=ROOT/'artifacts/E024/decoding-pilots'/folder
        summary=read(path/'summary.json')
        add(label,path,'summary.json',branch,summary['metrics'][branch])
    base_folder=ROOT/'runs/full-cohort-lead-bias/LEAD-2'
    saved=read(base_folder/'evaluation.json')
    matrix=np.load(base_folder/'document_metrics.npy',allow_pickle=False)
    expected={k:float(matrix[:,saved['metrics'].index(k)].mean()) for k in ('rouge1_f1','rouge2_f1','rougeL_f1')}
    entries['LEAD-2']={'folder':base_folder,'summary_path':base_folder/'evaluation.json',
        'manifest':ROOT/'runs/full-cohort-lead-bias/split_manifest.json',
        'prediction':base_folder/'predictions_logits.jsonl.gz','branch':None,'expected':expected,
        'documents':saved['documents'],'train_documents':0,'training_time':'— (no training)'}
    return entries


def load_documents(ids):
    fingerprints=read(ROOT/'runs/full-cohort-lead-bias/provided_labels.json')['splits']['dev']
    documents={}
    for ordinal,doc in enumerate(ids,1):
        path=SOURCE/f'{doc}.json';raw=path.read_bytes()
        require(cleaner.hashlib.sha256(raw).hexdigest()==fingerprints[doc]['source_sha256'],f'Canonical source changed: {doc}')
        source=json.loads(raw.decode('utf-8-sig'))
        documents[doc]={'sentences':[' '.join(t) for t in source['clean_article']],
                        'reference':' '.join(' '.join(t) for t in source['clean_summary'])}
        if ordinal%3000==0 or ordinal==len(ids):print(f'SOURCE {ordinal}/{len(ids)} verified',flush=True)
    return documents


def load_legacy_inputs(ids,documents,protected):
    report=read(BUNDLE/'bundle_manifest.json')
    require(sha256(BUNDLE/'bundle_manifest.json')==read(ROOT/'runs/E024/smatch-s42/config.json')['execution']['bundle_manifest_sha256'],'Frozen validation bundle changed')
    protected[str(BUNDLE/'bundle_manifest.json')]=sha256(BUNDLE/'bundle_manifest.json')
    rows={}
    for part in report['parts']:
        if part['split']!='dev':continue
        path=BUNDLE/part['name']
        require(sha256(path)==part['sha256'],'Frozen validation shard changed')
        protected[str(path)]=part['sha256']
        for row in torch.load(path,map_location='cpu',weights_only=True):
            doc=row['id'];expected=documents[doc]
            require(doc not in rows and row['sentences']==expected['sentences'] and row['reference']==expected['reference'],'Legacy tensor/source alignment mismatch')
            raw,adj=row['embeddings'],row['adjacency']
            require(raw.shape==(len(expected['sentences']),768) and adj.shape==(len(raw),len(raw)),'Legacy graph shape mismatch')
            require(bool(torch.isfinite(raw).all()) and bool(torch.isfinite(adj).all()) and bool((adj>=0).all()),'Invalid legacy graph input')
            edges=adj.nonzero(as_tuple=False).t().contiguous()
            rows[doc]=Data(x=raw,edge_index=edges,edge_weight=adj[edges[0],edges[1]])
    require(set(rows)==set(ids),'Missing validation tensors')
    return rows


def prediction_rows(entry,label,ids,documents,graphs):
    if entry['prediction'].exists():
        opener=gzip.open if entry['prediction'].suffix=='.gz' else open
        with opener(entry['prediction'],'rt',encoding='utf-8-sig') as stream:
            for line in stream:
                row=json.loads(line)
                if entry['branch']:row=dict(row[entry['branch']],id=row['id'])
                yield row
        return
    require(label in {f'E{i:03d}' for i in range(1,8)},f'Missing predictions for {label}')
    require(torch.cuda.is_available(),'CUDA required to reproduce the original seven legacy GPU runs')
    model,selector=legacy_model(entry['folder'],'cuda')
    config=read(entry['folder']/'config.json')
    with torch.inference_mode():
        for ordinal,doc in enumerate(ids,1):
            logits=model(graphs[doc].clone().to('cuda'))
            selected=selector(logits,documents[doc]['sentences'],config['selection']['top_k'],config['selection']['block_trigrams'])
            yield {'id':doc,'selected_sentences':selected,'summary':' '.join(documents[doc]['sentences'][i] for i in selected),'logits':logits.cpu().tolist()}
            if ordinal%3000==0 or ordinal==len(ids):print(f'INFERENCE {label}: {ordinal}/{len(ids)}',flush=True)
    del model
    torch.cuda.empty_cache()


def score_entry(label,entry,ids,documents,graphs,cache):
    generated=not entry['prediction'].exists()
    regeneration=OUTPUT/'regenerated'/f'{label}.jsonl.gz'
    if generated:regeneration.parent.mkdir(exist_ok=True)
    stream=gzip.open(regeneration.with_suffix('.gz.partial'),'wt',encoding='utf-8') if generated else None
    raw_rows,clean_rows,changed=[],[],[]
    count=0
    try:
        for count,row in enumerate(prediction_rows(entry,label,ids,documents,graphs),1):
            require(count<=len(ids) and row['id']==ids[count-1],f'Prediction ID/order mismatch: {label}')
            doc=documents[row['id']];selected=row['selected_sentences']
            require(selected==sorted(set(selected)) and 1<=len(selected)<=2 and all(type(i)is int and 0<=i<len(doc['sentences']) for i in selected),'Invalid saved selections')
            raw=cleaner.render(doc['sentences'],selected,False)
            require(raw==row['summary'],f'Historical summary/source mismatch: {label}/{row["id"]}')
            cleaned=cleaner.render(doc['sentences'],selected,True)
            vectors=[]
            for text in (raw,cleaned):
                key=row['id'],text
                if key not in cache:
                    score=cleaner.SCORER.score(doc['reference'],text)
                    cache[key]=np.array([v for r in ('rouge1','rouge2','rougeL') for v in (score[r].precision,score[r].recall,score[r].fmeasure)])
                vectors.append(cache[key])
            before,after=vectors
            for key in ('rouge1_f1','rouge2_f1','rougeL_f1'):
                expected=row.get(key,row.get('metrics',{}).get(key))
                if expected is not None:require(abs(before[METRICS.index(key)]-expected)<=1e-12,f'Per-document raw ROUGE mismatch: {label}')
            raw_rows.append(before);clean_rows.append(after);changed.append(raw!=cleaned)
            if stream:
                for key in ('rouge1_f1','rouge2_f1','rougeL_f1'):row[key]=float(before[METRICS.index(key)])
                stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    finally:
        if stream:stream.close()
    require(count==len(ids)==entry['documents'],f'Prediction count mismatch: {label}')
    before,after=np.stack(raw_rows),np.stack(clean_rows)
    raw_mean=dict(zip(METRICS,before.mean(axis=0).tolist()))
    require(all(abs(raw_mean[k]-v)<=1e-12 for k,v in entry['expected'].items()),f'Original aggregate ROUGE does not reproduce: {label}')
    if generated:
        regeneration.with_suffix('.gz.partial').replace(regeneration)
    np.savez_compressed(OUTPUT/f'{label.replace(" ","_")}.npz',raw=before,cleaned=after,changed=np.array(changed,dtype=bool))
    return {'status':'completed','documents':count,'raw':raw_mean,'cleaned':dict(zip(METRICS,after.mean(axis=0).tolist())),
        'changed_documents':sum(changed),'train_documents':entry['train_documents'],'training_time':entry['training_time'],
        'raw_prediction_reconstructed':generated,'prediction_evidence':str(regeneration if generated else entry['prediction']),
        'prediction_branch':entry['branch'],'checkpoint_selection':'original best raw dev ROUGE-1; unchanged checkpoint',
        'original_summary_path':str(entry['summary_path'])}


def publish(results):
    require(set(results)==EXPECTED_LABELS,'Incomplete cleanup catalog; refusing to publish an all-experiment table')
    rows=[]
    for name,result in results.items():
        for text in ('raw','cleaned'):
            rows.append({'experiment':name,'split':'dev','text':text,'documents':result['documents'],
                'train_documents':result['train_documents'],'changed_documents':result['changed_documents'],
                'raw_prediction_reconstructed':result['raw_prediction_reconstructed'],**result[text]})
    cleaner.csv_write(OUTPUT/'metrics.csv',rows)
    extra={}
    for label,(folder,description) in NEW_RUNS.items():
        result=results[label]
        extra[label]=[f'[{label}]({folder}/summary.json)',description,'Completed',
            *[f'{100*result["raw"][k]:.4f}' for k in ('rouge1_f1','rouge2_f1','rougeL_f1')],result['training_time']]
    lead=results['LEAD-2']
    extra['LEAD-2']=['[LEAD-2](runs/all-experiment-cleanup/report.md)','First two source sentences; no training','Evaluated baseline',
        *[f'{100*lead["raw"][k]:.4f}' for k in ('rouge1_f1','rouge2_f1','rougeL_f1')],'— (no training)']
    path=ROOT/'EXPERIMENTS.md';original=path.read_text(encoding='utf-8')
    text=update_overview(original,results,extra)
    text=text.replace('Updated 17 October 2026 from saved local run summaries/configurations and runtime metadata.',
        'Updated 30 October 2026 from saved local run summaries/configurations and verified validation rescoring.')
    text=re.sub(r'\d+ completed training experiments',f'{len(results)-3} completed training experiments',text,count=1)
    marker='\n**Cleanup columns:**'
    if marker not in text:
        boundary=text.index('\n**Current evidence:**')
        note='\n**Cleanup columns:** Same conservative publisher/Jakarta-prefix rule for every completed validation row, with sentence selections and references unchanged. Scores remain macro ROUGE F1 × 100 at the original raw-selected checkpoint. Historical training cohorts remain unchanged. E001–E007 validation predictions were reconstructed from their frozen checkpoints/model definitions and accepted only after all three original aggregate ROUGE scores reproduced within 1e-12. Not-run rows remain blank. The separate test tables retain original raw scores; no test rescoring was performed. [Complete cleanup audit](runs/all-experiment-cleanup/report.md).\n'
        text=text[:boundary]+note+text[boundary:]
    text=text.replace('E021 instead uses dataset extractive labels.','E021 and E056 instead use dataset extractive labels.')
    text=text.replace('starts from scratch; test evaluation is disabled. No result is available yet.',
        'completed from scratch; test evaluation was disabled. The completed REMATCH run and its raw/cleaned validation scores are recorded in the overview above and in [its saved summary](runs/E024/rematch-s42/training_summary.json).')
    test_section=lambda value: re.search(r'(?s)## 5\. Held-Out Test Results.*?(?=## 6\.)',value).group(0)
    require(test_section(original)==test_section(text),'Historical test section must remain unchanged')
    lines=['# Uniform cleanup ROUGE for all recorded validation experiments','',
        'Same fixed publisher/Jakarta prefix rule as the earlier cleanup study. No new training, label changes, sentence reselection, checkpoint selection, test scoring or FLAG execution.',
        'All entries use the same 10,972 validation IDs and canonical references. Historical training cohorts remain separate and are recorded in metrics.csv.',
        'E001–E007 required only frozen-checkpoint inference because their old per-document predictions were not retained. Their original aggregate R1/R2/RL must reproduce within 1e-12 before any cleanup score is accepted. This is not a claim of byte-identical original per-document predictions that were never saved.', '',
        '| Experiment | Raw R1 | Clean R1 | Raw R2 | Clean R2 | Raw RL | Clean RL | Changed docs |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,r in results.items():
        values=[r[text][metric] for metric in ('rouge1_f1','rouge2_f1','rougeL_f1') for text in ('raw','cleaned')]
        lines.append('| '+name+' | '+' | '.join(f'{100*v:.4f}' for v in values)+f' | {r["changed_documents"]} |')
    lines+=['','ROUGE/rates use 0–1 in CSVs and 0–100 in this table; counts retain raw units. Per-document NPZ matrices preserve before/after scores and change flags. Existing source predictions and checkpoints are protected by checksum.',
            'These are descriptive post-hoc validation comparisons, not untouched test results. No checkpoint or cleanup rule was tuned using cleaned scores. No new bootstrap intervals are introduced for this catalog; earlier study intervals retain their original comparison scopes.']
    (OUTPUT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    path.write_text(text,encoding='utf-8')


def main():
    started=time.monotonic();torch.set_num_threads(4)
    require(not OUTPUT.exists(),'Preserving existing all-experiment cleanup output')
    entries=catalog()
    require(set(entries)==EXPECTED_LABELS,'Expected 38 training configurations, two decoding pilots and LEAD-2')
    locked=read(ROOT/'datasets/locks/liputan6_train_116663/split_manifest.json');ids=locked['dev']
    protected={str(ROOT/'datasets/locks/liputan6_train_116663/split_manifest.json'):sha256(ROOT/'datasets/locks/liputan6_train_116663/split_manifest.json')}
    require(sha256(cleaner.__file__)==read(cleaner.OUTPUT/'provenance.json')['runner_sha256'],'Cleanup rule implementation changed')
    require(version('rouge-score')==read(cleaner.OUTPUT/'provenance.json')['packages']['rouge-score'],
            'ROUGE version differs from the existing cleanup study')
    for name,entry in entries.items():
        require(read(entry['manifest'])['dev']==ids,f'Historical dev cohort differs: {name}')
        for path in (entry['summary_path'],entry['manifest'],entry['prediction'],entry['folder']/'config.json',entry['folder']/'best.pt',entry['folder']/'train_gcn.source.ipynb'):
            if path.is_file():protected[str(path)]=sha256(path)
    for name,path in (('E024 parent completion',cleaner.STUDY/'completion.json'),('cleanup parent completion',cleaner.OUTPUT/'completion.json')):
        done=read(path);require(done['status']=='completed','Incomplete prior study')
        require(sha256(path.parent/'checksums.json')==done['checksums_sha256'],'Prior checksum receipt changed')
        for filename,expected in read(path.parent/'checksums.json').items():
            require(sha256(path.parent/filename)==expected,f'Prior protected input changed: {filename}')
            protected[str(path.parent/filename)]=expected
        for filename in ('completion.json','checksums.json'):
            protected[str(path.parent/filename)]=sha256(path.parent/filename)
    for path in (Path(__file__),Path(cleaner.__file__),ROOT/'codex/audits/report_experiment_runtimes.py'):
        protected[str(path)]=sha256(path)
    documents=load_documents(ids)
    OUTPUT.mkdir();(OUTPUT/'regenerated').mkdir()
    shutil.copy2(Path(__file__),OUTPUT/'audit.source.py')
    write(OUTPUT/'dev_manifest.json',{'dev':ids})
    missing=[name for name,entry in entries.items() if not entry['prediction'].exists()]
    print(f'CATALOG {len(entries)} completed configurations; inference-only recovery needed for {missing}',flush=True)
    graphs=load_legacy_inputs(ids,documents,protected) if missing else {}
    results={};cache={}
    for name,entry in entries.items():
        result=score_entry(name,entry,ids,documents,graphs,cache)
        results[name]=result
        write(OUTPUT/'results.partial.json',results)
        print(f'CLEANUP {name}: {100*result["raw"]["rouge1_f1"]:.4f} -> {100*result["cleaned"]["rouge1_f1"]:.4f}',flush=True)
    for name,expected in protected.items():require(sha256(name)==expected,f'Historical input changed: {name}')
    write(OUTPUT/'results.json',results)
    publish(results)
    (OUTPUT/'results.partial.json').unlink()
    write(OUTPUT/'provenance.json',{'protected_inputs':protected,'runner_sha256':sha256(__file__),
        'cleanup_runner_sha256':sha256(cleaner.__file__),'prefix_regex':cleaner.PREFIX.pattern,
        'packages':{p:version(p) for p in ('torch','torch-geometric','numpy','rouge-score')},
        'device_for_reconstruction':torch.cuda.get_device_name() if missing else None,
        'no_training':True,'test_evaluated':False,'raw_rouge_tolerance':1e-12,'cohort_changed':False})
    write(OUTPUT/'checksums.json',{str(p.relative_to(OUTPUT)):sha256(p) for p in OUTPUT.rglob('*') if p.is_file() and p.name not in ('checksums.json','completion.json')})
    write(OUTPUT/'completion.json',{'status':'completed','configurations':len(results),'completed_training_configurations':len(results)-3,
        'dev_documents':len(ids),'inference_reconstructed':missing,'no_training':True,'test_evaluated':False,
        'original_inputs_unchanged':True,'checksums_sha256':sha256(OUTPUT/'checksums.json'),
        'elapsed_seconds':time.monotonic()-started,'finished_utc':datetime.now(timezone.utc).isoformat()})
    print('ALL RECORDED VALIDATION CLEANUP SCORES SAVED; EXPERIMENTS.md updated',flush=True)


if __name__=='__main__':main()
