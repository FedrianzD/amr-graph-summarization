"""Produce a reviewable Markdown rewrite from saved experiment evidence."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'codex/audits'))
from report_experiment_runtimes import collect, RUNS

CHANGES = {
1: 'Baseline: SBERT + residual SMATCH GCN; top10k factuality; uncapped greedy labels',
2: 'E001 + cap greedy ROUGE-1 labels at two sentences',
3: 'E002 + increase train cohort to top50k factuality',
4: 'E003 + constant learning rate 1e-3 → 3e-4',
5: 'E004 + Adam weight decay 0 → 1e-4',
6: 'E004 + dropout 0.3 → 0.2',
7: 'E004 + concatenate both GCN layers for scoring',
8: 'E007 + remove inter-sentence edges; retain self-loops',
9: 'E007 + constant learning rate 3e-4 → 1e-4',
10: 'E007 + unweighted BCE (positive-class weight = 1)',
11: 'E007 + LayerNorm', 12: 'E007 + document mean context',
13: 'E007 + SMATCH-aware GATv2', 14: 'E007 + seed123 reference replication',
15: 'Frozen E008–E013 challenger + seed123 replication',
16: 'E007 + fixed absolute sinusoidal position16; input768 → 784',
17: 'E016 + document mean context in scoring head',
18: 'E016 + adaptive SMATCH threshold: retain scores > mean + population SD',
19: 'E016 + LayerNorm', 20: 'E016 + replace GCN with SMATCH-aware GATv2',
21: 'E019 + dataset extractive_summary labels instead of greedy oracle labels',
22: 'E019 + all116,663 validated train documents; no factuality cutoff',
23: 'E022 + training budget10 → 20 epochs',
24: 'E022 + constant learning rate3e-4 → 1e-4',
25: 'E024 + warmup4000 updates to1e-4, then inverse-square-root decay',
26: 'E024 + relative sinusoidal position16; position index normalized to[0,1]',
27: 'E024 + trainable absolute position16, initialized from sinusoidal values',
28: 'E024 + fixed sinusoidal positional dimensions16 → 32',
29: 'E024 + top50k factuality cohort; recompute positive-class weight',
30: 'E024 + document-balanced weighted BCE',
31: 'E024 + BCE +0.2 × pairwise ranking loss',
32: 'E024 + BCE +0.2 × document listwise loss',
33: 'E024 + top3 positive SMATCH neighbors; symmetric union',
34: 'E024 + training-only undirected DropEdge probability0.2',
35: 'E024 + scoring inputs concat(h1,h2,P(x))',
36: 'E024 + hidden256 → 512; scoring head1024 → 256 → 1',
37: 'E024 + both hidden dropouts0.3 → 0.1',
38: 'E024 + Adam weight decay0 → 0.001',
39: 'E024 + seed123 reference replication',
40: 'Frozen E030–E038 challenger + seed123 replication',
41: 'E024 + constant LR5e-5', 42: 'E024 + constant LR7.5e-5',
43: 'E024 + constant LR1.5e-4', 44: 'E024 + constant LR2e-4',
45: 'E024 + both hidden dropouts0.3 → 0.2',
46: 'E024 + both hidden dropouts0.3 → 0.4',
47: 'E024 + Adam weight decay1e-5', 48: 'E024 + Adam weight decay1e-4',
49: 'E024 + Adam weight decay5e-4',
50: 'E024 + BCE +0.05 × document listwise loss',
51: 'E024 + BCE +0.1 × document listwise loss',
52: 'E024 + BCE +0.5 × document listwise loss',
53: 'E024 + top5 positive SMATCH neighbors; symmetric union',
54: 'E024 + top8 positive SMATCH neighbors; symmetric union',
55: 'E024 + hidden256 → 384; scoring head768 → 192 → 1',
}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def prepare():
    import re
    current_document = (ROOT / 'EXPERIMENTS.md').read_text(encoding='utf-8')
    pilot_match = re.search(r'(<a id="e024-decoding-pilot"></a>.*?)(?=<a id="e025"></a>)', current_document, re.S)
    pilot_section = pilot_match.group(1).strip() if pilot_match else None
    pilot_path = ROOT / 'artifacts/E024/decoding-pilots/e024_paper_selector_dev/summary.json'
    pilot = read(pilot_path) if pilot_section and pilot_path.exists() else None
    pilot_test_path = ROOT / 'artifacts/E024/decoding-pilots/e024_paper_selector_test/summary.json'
    pilot_test = read(pilot_test_path) if pilot and pilot_test_path.exists() else None
    smatch_path = ROOT / 'artifacts/E024/decoding-pilots/e024_smatch_selector_dev/summary.json'
    smatch_pilot = read(smatch_path) if pilot_section and smatch_path.exists() else None
    durations = {row['experiment']: row for row in collect(ROOT)}
    runs = {}
    for experiment, name in RUNS.items():
        folder = ROOT / 'runs' / name
        if not (folder / 'training_summary.json').exists():
            continue
        summary, config, history = [read(folder / file) for file in ('training_summary.json', 'config.json', 'history.json')]
        if summary['status'] != 'completed':
            continue
        assert summary['epochs'] == len(history)
        assert max(row['rouge1_f1'] for row in history) == summary['dev_metrics']['rouge1_f1']
        runs[experiment] = dict(folder=folder, summary=summary, config=config)
    assert len(runs) == 31
    def status(experiment):
        if experiment in runs:
            return 'Completed'
        if experiment == 'E037':
            return 'Cancelled; prepared again'
        if 11 <= int(experiment[1:]) <= 15:
            return 'Not run; paused'
        return 'Prepared; no saved result'
    def score(metrics):
        return ' | '.join(f'{100*metrics[k]:.4f}' for k in ('rouge1_f1', 'rouge2_f1', 'rougeL_f1'))
    def duration(experiment):
        value = durations.get(experiment, {}).get('training_dev_hms')
        return value if value and value != 'not recorded' else '—'
    lines = ['# Liputan6 Experiment Record', '',
        '## 1. All Experiments at a Glance', '',
        'Updated 17 October 2026 from saved local run summaries/configurations and runtime metadata. '
        'Scores are **dev macro ROUGE F1 ×100 at the best dev ROUGE-1 checkpoint**. '
        'Changes are relative to the named parent, not the preceding table row. '
        'A dash means no completed result is available locally.', '',
        '| Experiment | Changes from parent | Status | ROUGE-1 | ROUGE-2 | ROUGE-L | Train + dev time |',
        '| --- | --- | --- | ---: | ---: | ---: | --- |']
    for number in range(1, 56):
        experiment = f'E{number:03d}'
        metrics = score(runs[experiment]['summary']['dev_metrics']) if experiment in runs else '— | — | —'
        lines.append(f'| [{experiment}](#{experiment.lower()}) | {CHANGES[number]} | {status(experiment)} | {metrics} | {duration(experiment)} |')
        if experiment == 'E024' and pilot:
            lines.append('| [E024 decoding pilot](#e024-decoding-pilot) | Same E024 checkpoint; replace trigram blocking with 8–55-token length filtering and TF-IDF cosine redundancy > 0.5; retain top-2 cap | Completed; '+ ('dev + test' if pilot_test else 'dev only') + ' | ' +
                score(pilot['metrics']['paper_style']) + ' | 00:01:36 (dev only) |')
        if experiment == 'E024' and smatch_pilot:
            lines.append('| [E024 SMATCH decoding pilot](#e024-smatch-decoding-pilot) | Same E024 checkpoint and 8–55-token filter; reject maximum pairwise SMATCH > 0.5 to selected sentences instead of TF-IDF; retain top-2 cap | Completed; dev only | ' +
                score(smatch_pilot['metrics']['smatch_style']) + ' | 00:01:21 (dev only) |')
    lines += ['', '**Current evidence:**31 completed experiments. E024 has the highest recorded dev '
        'ROUGE-1 (34.9794); the35-point target has not been reached. E037 has no final result. '
        'Prepared rows describe intended configurations, not measured outcomes.', '',
        '## 2. How to Read the Comparisons', '',
        '### Dataset and cohort rules', '',
        '- E001–E002: top10,000 factuality-ranked AMR-complete train documents.',
        '- Completed E003–E021 and E029: top50,000 factuality-ranked AMR-complete train documents.',
        '- E022–E028 and E030 onward:116,663 validated train documents, without a factuality cutoff.',
        '- Full validation and held-out test cohorts:10,972 documents each. Test results are separated in Section5.',
        '- New full-cohort runs must consume the exact ordered lists in '
        '[the authoritative manifest](datasets/locks/liputan6_train_116663/split_manifest.json), '
        'with [lock metadata](datasets/locks/liputan6_train_116663/lock.json). '
        'Keep historical cohorts unchanged; missing locked inputs must stop preparation/training.', '',
        '### Labels, prediction, and checkpoint selection', '',
        '- Greedy labels add the sentence giving the largest ROUGE-1 F1 improvement against the abstractive reference. '
        'E001 is uncapped; subsequent oracle experiments cap labels at two. E021 instead uses dataset extractive labels.',
        '- Prediction selects at most two ranked sentences with trigram blocking, restored to source order.',
        '- Select checkpoints by highest dev ROUGE-1 F1. Training is from scratch; ten epochs except E023, which uses20.',
        '- Weighted BCE uses the training negative/positive label ratio unless the experiment changes it. '
        'Sentence F1 and BCE across different label definitions are not directly comparable.', '',
        '### Architecture and positional features', '',
        'The early baseline is a two-layer residual GCN with hidden256 and a sentence-scoring MLP. '
        'E007 concatenates both GCN layers; E016 explicitly appends fixed sinusoidal position16 '
        'to the supplied768-dimensional features, producing784 input channels. '
        'Earlier assumptions about positions already being present were unverified. '
        'E019 adds LayerNorm. Existing SMATCH weights are retained unless the row changes the graph.', '',
        'E024 is the reference for E026–E055:116,663 train documents, full dev, position16, '
        'LayerNorm, concatenate both GCN layers, hidden256, dropout0.3, Adam constant LR1e-4, '
        'weight decay0, batch16, ten epochs, seed42, cap-two greedy labels and top2/trigram prediction. '
        'E029 changes the cohort; E039/E040 change the seed.', '',
        '## 3. Runtime and Resource Records', '',
        'Durations cover all epochs, including dev evaluation and checkpoint writes, after model '
        'initialization. They exclude input verification/loading. Worker total includes instrumented '
        'setup and training, but excludes process startup/imports. `~` denotes an approximation '
        'reconstructed from rounded training progress bars and dev logs, excluding checkpoint overhead. '
        'File timestamps were never used to estimate runtime.', '',
        'Hardware and execution conditions differ, so these are historical durations rather than '
        'controlled speed benchmarks. E020 includes only the successful retry; discarded/interrupted '
        'attempts are not included in completed-run times.', '',
        '| Experiment | Train documents | Epochs | Train + dev | Worker total | Device |',
        '| --- | ---: | ---: | --- | --- | --- |']
    for experiment, run in sorted(runs.items()):
        row = durations[experiment]
        lines.append(f"| {experiment} | {run['config']['train_documents']:,} | {run['summary']['epochs']} | {duration(experiment)} | {row.get('worker_total_hms') or '—'} | {row.get('device') or 'Not recorded in timing metadata'} |")
    lines += ['', '### Timing provenance and regeneration', '',
        'Per-run `training_resources.json`, `execution_timing.json` and `training.log` are the evidence. '
        'The machine-readable [runtime report](artifacts/reports/experiment-runtimes/runtimes.json) and '
        '[generated runtime table](artifacts/reports/experiment-runtimes/RUNTIMES.md) can be refreshed with:', '',
        '```powershell',
        'conda run --name generate_amr python codex/audits/report_experiment_runtimes.py',
        'conda run --name generate_amr python codex/checks/check_experiment_runtimes.py', '```', '',
        'Regeneration refreshes the detailed timing artifacts; update this record when new results are accepted.', '',
        '## 4. Experiment Details in Numerical Order', '']
    notes = {
        'E001': 'Training/prediction budgets differ: oracle labels are uncapped but prediction remains capped at two.',
        'E005': 'ParentE004 was selected by dev ROUGE-1 over E003. This keeps Adam and changes coupled weight decay; it does not switch to AdamW.',
        'E006': 'Uses E004 learning rate3e-4 and weight decay0; it does not inherit E005 weight decay.',
        'E007': 'Head512→128→1. Both access to intermediate graph representations and head capacity change.',
        'E016': 'Position indices reset per document. Fixed sinusoidal values are concatenated, not added, to the embeddings.',
        'E018': 'Threshold uses population standard deviation over unique off-diagonal pairs including zeros; retain weights unchanged.',
        'E020': 'The original attempt failed. The reported scores and runtime belong to the successful retry; failed-attempt cost is excluded.',
        'E021': 'Stored extractive labels are uncapped; prediction remains capped at two. ROUGE still uses abstractive references.',
        'E022': 'All116,663 documents passed input validation. The original eligibility audit found116,664 AMR-index-complete documents; one invalid matrix/document was excluded before this cohort was locked.',
        'E025': 'Schedule lr(t)=1e-4×min(t/4000,sqrt(4000/t)); t starts1 before the optimizer update and continues across epochs.',
        'E026': 'Uses sentence_index/max(sentence_count−1,1) inside the sinusoidal formula, without rescaling. This produces less variation than absolute indices.',
        'E027': 'Trainable406×16 position table adds6,496 parameters; initialized from absolute sinusoidal values. Longer documents clamp to the last training bucket.',
        'E029': 'Historical50k comparison, not the default cohort for new full-cohort training. Positive weight is recomputed for the smaller cohort.',
        'E030': 'Weighted BCE is averaged within each document, then equally across documents. Keep the original positive-class weight.',
        'E031': 'Average softplus(logit_negative−logit_positive) over every positive/negative pair per eligible document, then over eligible documents. Retain node-averaged BCE.',
        'E032': 'Log-softmax over document sentence logits; uniform target over oracle positives. Average over documents with positives. Retain node-averaged BCE.',
        'E033': 'Select strongest positive off-diagonal neighbors, break ties by sentence index, symmetrize by union and retain original weights. GCN adds self-loops.',
        'E034': 'Sample symmetric edge removals using a dedicated seeded generator; share masks across GCN layers. No inverse-probability scaling. Dev uses the full graph.',
        'E035': 'Reuse the residual projection P(x); head768→128→1. This adds a direct pre-aggregation feature path.',
        'E036': 'Both GCN layers, LayerNorms and residual projection follow hidden512. Head1024→256→1.',
    }
    for number in range(1, 56):
        experiment = f'E{number:03d}'
        lines += [f'<a id="{experiment.lower()}"></a>', '', f'### {experiment}', '',
                  f'- **Change:** {CHANGES[number]}.', f'- **Status:** {status(experiment)}.']
        if experiment in runs:
            run = runs[experiment]; config = run['config']; summary = run['summary']; row = durations[experiment]
            folder = run['folder'].relative_to(ROOT).as_posix()
            lines += [f"- **Training:** {config['train_documents']:,} documents; {summary['epochs']} epochs; seed{config['training']['seed']}; best epoch{summary['best_epoch']}.",
                '- **Dev R1 / R2 / RL:** ' + score(summary['dev_metrics']).replace(' | ', ' / ') + '.',
                f"- **Runtime:** {duration(experiment)} train+dev; worker total {row.get('worker_total_hms') or 'not recorded'}.",
                f'- **Evidence:** [summary]({folder}/training_summary.json), [config]({folder}/config.json), [history]({folder}/history.json), [log]({folder}/training.log).']
            if (run['folder'] / 'test_metrics.json').exists():
                test = read(run['folder'] / 'test_metrics.json')
                lines.append('- **Held-out test R1 / R2 / RL:** ' + score(test['metrics']).replace(' | ', ' / ') +
                    f'; selected epoch {test["checkpoint_epoch"]}. [Test metrics]({folder}/test_metrics.json).')
        elif number <= 15:
            lines += ['- **Plan:** [E008–E015](archive/plans/EXPERIMENT_PLAN_E008_E015.md). The queue was paused after completed E010; no measured scores or runtime exist for this row.']
        else:
            lines += ['- **Plan:** [E037–E055](archive/plans/EXPERIMENT_PLAN_E041_E055.md). No new completed result is available locally.']
            if experiment == 'E037':
                lines += ['- **History:** cancelled during the local attempt; its incomplete output was recycled. It is included again in the prepared follow-up notebooks.']
            if experiment == 'E040':
                lines += ['- **Selection:** freeze the best completed E030–E038 configuration by dev ROUGE-1 before E039 begins; E041–E055 do not enter this selection.']
        if experiment in notes:
            lines.append('- **Method note:** ' + notes[experiment])
        lines.append('')
        if experiment == 'E024' and pilot:
            lines.extend([pilot_section, ''])
    lines += ['## 5. Held-Out Test Results', '',
        'Test scores are recorded separately from the dev selection table. Only explicit '
        'post-selection test evaluations are included here; they must not guide subsequent tuning.', '',
        '| Experiment | Selected epoch | Test documents | ROUGE-1 | ROUGE-2 | ROUGE-L | Evidence |',
        '| --- | ---: | ---: | ---: | ---: | ---: | --- |']
    for experiment, run in sorted(runs.items()):
        folder = run['folder']
        if not (folder / 'test_metrics.json').exists():
            continue
        test = read(folder / 'test_metrics.json')
        relative = folder.relative_to(ROOT).as_posix()
        lines.append(f"| {experiment} | {test['checkpoint_epoch']} | {test['metrics']['documents']:,} | {score(test['metrics'])} | [test metrics]({relative}/test_metrics.json) |")
    if pilot_test:
        lines.append('| E024 decoding pilot | 8 | 10,972 | ' + score(pilot_test['metrics']['paper_style']) +
            ' | [test metrics](artifacts/E024/decoding-pilots/e024_paper_selector_test/summary.json) |')
    lines += ['', '### External comparison', '',
        'Supplied Lina paper material reports test R1/R2/RL37.81/20.83/30.67 for adaptive '
        'cosine graphs. E019 records37.4948/20.6244/30.3551. These are descriptive results '
        'from different training/model/label settings, not a controlled graph ablation. '
        'See [the Lina comparison audit](docs/research/LINA_COMPARISON_AUDIT.md) for limitations.', '',
        '## 6. Interpretation and Limitations', '',
        '- The largest observed increase follows explicit positional encoding (E016). '
        'Single-seed observations do not isolate all causes or establish statistical reliability.',
        '- E024 remains the best original training configuration by dev ROUGE-1. None of completed E026–E036 exceeds it; '
        'E028 is closest at34.9681, lower by0.0113 points.',
        '- Tiny gains or losses are exploratory. Planned second-seed confirmations have no saved results yet.',
        '- Selecting among many dev trials creates optimistic selection bias. Do not tune on test results.',
        '- Seeds do not guarantee bitwise-identical CUDA graph operations. Package versions, hardware, '
        'feature provenance and input hashes remain separate from the cohort lock.', '',
        '## 7. Plans and Artifacts', '',
        '- [E008–E015 plan](archive/plans/EXPERIMENT_PLAN_E008_E015.md).',
        '- [E030–E040 protocol](archive/plans/EXPERIMENT_PLAN_E030_E040.md).',
        '- [E037–E055 follow-up plan](archive/plans/EXPERIMENT_PLAN_E041_E055.md).',
        '- Local and Colab follow-up notebooks: '
        '[local](notebooks/liputan6/local/train_gcn_local_e037_e055.ipynb), '
        '[Colab](notebooks/liputan6/colab/train_gcn_colab_e037_e055.ipynb).',
        '',
        'Run/bundle snapshots are preserved. No training, test evaluation, cohort change, '
        'or checkpoint modification was performed to reorganize this document.', '']
    document = '\n'.join(lines)
    if pilot:
        document = document.replace('**Current evidence:**31 completed experiments. E024 has the highest recorded dev '
            'ROUGE-1 (34.9794); the35-point target has not been reached.',
            '**Current evidence:** 31 completed training experiments, plus one temporary decoding pilot. '
            'E024 has the highest original dev ROUGE-1 among training configurations (34.9794). '
            'Its paper-style decoding pilot reaches 35.0128, a small exploratory gain of 0.0334 points using the same checkpoint.')
    if smatch_pilot:
        document = document.replace('plus one temporary decoding pilot.', 'plus two temporary decoding pilots.')
        document = document.replace('a small exploratory gain of 0.0334 points using the same checkpoint.',
            'a small exploratory gain of 0.0334 points using the same checkpoint. The SMATCH decoding pilot reaches 35.0064 on dev.')
    # Normalize presentation of numeric settings without changing experiment IDs or paths.
    import re
    fragments = re.split(r'(\]\([^\n)]+\)|`[^`\n]+`)', document)
    for index in range(0, len(fragments), 2):
        fragments[index] = re.sub(r'(?<![A-Za-z0-9_])(top|seed|position|input|all|budget|rate|warmup|to|dimensions|probability|head|hidden|dropouts|dropout|LR|batch|epoch|supplied|producing|by|at|records|adds|Trainable)(?=\d)', r'\1 ', fragments[index])
    document = ''.join(fragments)
    document = document.replace('×100', '× 100').replace('**31', '** 31').replace('by0.', 'by 0.')
    document = document.replace('weight decay0', 'weight decay 0').replace('406×16', '406 × 16')
    document = document.replace('E024:116', 'E024: 116').replace(':10,972', ': 10,972')
    document = document.replace('with20', 'with 20').replace('from1', 'from 1')
    document = document.replace('R1/R2/RL37', 'R1/R2/RL 37').replace('BCE +0.', 'BCE + 0.')
    document = document.replace(' at34.', ' at 34.').replace('by0.', 'by 0.')
    output = ROOT / 'artifacts/experiment_record_cleanup'
    output.mkdir(exist_ok=True)
    (output / 'EXPERIMENTS.proposed.md').write_text(document, encoding='utf-8')
    (output / 'runtimes.refreshed.json').write_text(json.dumps(durations, indent=2), encoding='utf-8')
    print(f'Proposed {len(runs)} completed and {55-len(runs)} non-completed experiments; {len(lines)} lines: {output}')


if __name__ == '__main__':
    prepare()
