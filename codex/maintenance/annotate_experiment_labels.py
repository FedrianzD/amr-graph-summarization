"""Annotate EXPERIMENTS.md with verified training-label sources after cleanup publication."""
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[2]
CLEANUP=ROOT/'runs/all-experiment-cleanup'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def label_name(cell):
    match=re.match(r'^\[([^\]]+)\]',cell.strip())
    return match.group(1) if match else cell.strip()


def training_label(name,configs):
    name=label_name(name)
    if name=='LEAD-2':return 'No training'
    match=re.match(r'^(E\d{3})(?:\b|-)',name)
    if not match:raise ValueError(f'Unrecognized experiment label: {name}')
    experiment=match.group(1)
    config=configs.get(name,configs.get(experiment))
    planned=False
    if config is None:
        number=int(experiment[1:])
        if 11<=number<=15:config=configs['E007']
        elif 37<=number<=55:config=configs['E024']
        else:raise ValueError(f'No verified label configuration for {name}')
        planned=True
    oracle=config['oracle'];method=oracle['algorithm']
    if method=='canonical-extractive_summary':
        result='Original dataset (`extractive_summary`)'
    elif method=='greedy-best-improvement':
        cap=oracle['max_sentences']
        result=f'Our generated ROUGE oracle ({"uncapped" if cap is None else f"max {cap}"})'
    else:raise ValueError(f'Unrecognized supervision method: {method}')
    return ('Planned: ' if planned else '')+result


def pieces(line):return line.rstrip('\r\n').split('|')


def endline(line):return line[len(line.rstrip('\r\n')):]


def is_separator(line):
    if not line.startswith('|'):return False
    return all(re.fullmatch(r':?-{3,}:?',v.strip()) for v in pieces(line)[1:-1])


def strip_label_columns(text):
    lines=text.splitlines(keepends=True);index=0
    while index+1<len(lines):
        if lines[index].startswith('|') and is_separator(lines[index+1]):
            header=[v.strip() for v in pieces(lines[index])[1:-1]]
            if 'Training labels' in header:
                column=header.index('Training labels')+1
                end=index
                while end<len(lines) and lines[end].startswith('|'):
                    row=pieces(lines[end])
                    if len(row)!=len(header)+2:raise ValueError('Malformed annotated table')
                    row.pop(column)
                    lines[end]='|'.join(row)+endline(lines[end]);end+=1
                index=end;continue
        index+=1
    return ''.join(lines)


def annotate_tables(text,configs):
    lines=strip_label_columns(text).splitlines(keepends=True);index=0
    while index+1<len(lines):
        if lines[index].startswith('|') and is_separator(lines[index+1]):
            header=[v.strip() for v in pieces(lines[index])[1:-1]]
            if header and header[0] in ('Experiment','Configuration'):
                end=index
                while end<len(lines) and lines[end].startswith('|'):
                    row=pieces(lines[end])
                    if len(row)!=len(header)+2:raise ValueError('Malformed experiment table')
                    value='Training labels' if end==index else ('---' if end==index+1 else training_label(row[1],configs))
                    row.insert(2,f' {value} ')
                    lines[end]='|'.join(row)+endline(lines[end]);end+=1
                index=end;continue
        index+=1
    return ''.join(lines)


def main():
    completion=CLEANUP/'completion.json'
    if not completion.exists():
        print('DEFERRED: the active cleanup audit must finish publishing the overview first.')
        return
    done=read(completion)
    if done['status']!='completed':raise ValueError('Cleanup catalog is not complete')
    if digest(CLEANUP/'checksums.json')!=done['checksums_sha256']:raise ValueError('Cleanup receipt changed')
    results=read(CLEANUP/'results.json');provenance=read(CLEANUP/'provenance.json')
    if digest(CLEANUP/'results.json')!=read(CLEANUP/'checksums.json')['results.json']:raise ValueError('Cleanup results changed')
    configs={};source_hashes={}
    for name,result in results.items():
        path=Path(result['original_summary_path']).parent/'config.json'
        if path.exists():
            expected=provenance['protected_inputs'].get(str(path))
            if expected is None or digest(path)!=expected:raise ValueError(f'Unverified training config: {path}')
            configs[name]=read(path);source_hashes[str(path)]=expected
    path=ROOT/'EXPERIMENTS.md';before=path.read_text(encoding='utf-8')
    after=annotate_tables(before,configs)
    if strip_label_columns(after)!=strip_label_columns(before):raise ValueError('Unexpected score/content changes while annotating labels')
    begin,end='<!-- TRAINING-LABELS:BEGIN -->','<!-- TRAINING-LABELS:END -->'
    note='\n'.join([begin,'','**Training labels:** “Our generated ROUGE oracle” means the saved greedy ROUGE-1 supervision; E001 is uncapped and subsequent oracle runs use at most two targets. “Original dataset” means the provided `extractive_summary` targets, retained without truncation (E021 and E056). LEAD-2 has no training. “Planned” identifies runs without a completed model.',
        'This column describes training supervision only. ROUGE always uses the unchanged abstractive `clean_summary` reference; sentence-selection metrics may separately compare against either label set. Adding these annotations does not rescore the historical test results.','',end])
    if begin in after:
        if after.count(begin)!=1 or after.count(end)!=1:raise ValueError('Malformed training-label note')
        after=after[:after.index(begin)]+note+after[after.index(end)+len(end):]
    else:
        heading='### Labels, prediction, and checkpoint selection\n'
        if heading not in after:raise ValueError('Training-label documentation section missing')
        after=after.replace(heading,heading+'\n'+note+'\n',1)
    path.write_text(after,encoding='utf-8')
    receipt={'status':'completed','training_config_sha256':source_hashes,'score_cells_unchanged':True,
        'document_before_sha256':hashlib.sha256(before.encode('utf-8')).hexdigest(),
        'document_after_sha256':hashlib.sha256(after.encode('utf-8')).hexdigest(),
        'formatter_sha256':digest(Path(__file__)),'supervision_only':True,'test_rescored':False}
    (ROOT/'codex/reports/experiment_label_annotations_2026-10-30.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(f'ANNOTATED: training-label sources in experiment tables, verified against {len(source_hashes)} saved configurations; scores unchanged.')


if __name__=='__main__':main()
