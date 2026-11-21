"""Train position16 follow-ups from the frozen E016 bundle; keep best.pt only."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/liputan6
import project_layout  # noqa: E402
from project_layout import run_file  # noqa: E402
project_layout.add_script_dirs()

STUDY_IDS = tuple(f'E{i:03d}' for i in range(30, 56))
EXPANDED_IDS = ('E022', 'E023', 'E024', 'E025', 'E026', 'E027', 'E028', 'E061') + STUDY_IDS


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_e022_reference(scope, config, reference, manifest, report, bundle, expected_experiment='E022'):
    """Reject protocol/cohort drift before applying a declared intervention."""
    parent = json.loads((run_file(reference, 'config.json')).read_text(encoding='utf-8'))
    summary = json.loads((run_file(reference, 'training_summary.json')).read_text())
    history = json.loads((run_file(reference, 'history.json')).read_text())
    assert summary['status'] == 'completed' and summary['epochs'] == len(history) == 10
    assert f'{expected_experiment} TRAINING COMPLETED' in (run_file(reference, 'training.log')).read_text()
    assert json.loads((run_file(reference, 'split_manifest.json')).read_text()) == manifest
    assert parent['execution']['experiment'] == expected_experiment
    assert parent['execution']['bundle_manifest_sha256'] == digest(bundle / 'bundle_manifest.json')
    assert report['coverage']['train_documents'] == len(manifest['train']) == 116663
    assert len(manifest['dev']) == 10972
    for key in ('architecture', 'model', 'position_encoding', 'selection', 'oracle',
                'document_context', 'hidden_normalization', 'graph_policy', 'checkpoint_metric',
                'train_documents', 'split_manifest_sha256', 'training_selection', 'score_column'):
        assert config[key] == parent[key], f'E022 protocol changed: {key}'
    assert config['training'] == parent['training'], 'Unexpected training change before epoch override'
    for constant, key in (('EPOCHS', 'epochs'), ('BATCH_SIZE', 'batch_size'), ('LEARNING_RATE', 'lr'),
                          ('WEIGHT_DECAY', 'weight_decay'), ('GRADIENT_CLIP', 'gradient_clip'),
                          ('POS_WEIGHT', 'requested_pos_weight'), ('PATIENCE', 'patience'), ('SEED', 'seed')):
        assert scope[constant] == parent['training'][key], f'Execution constant changed: {constant}'
    assert scope['DROPOUT'] == parent['model']['dropout']
    assert scope['HIDDEN_DIM'] == parent['model']['hidden']
    assert scope['TOP_K'] == parent['selection']['top_k']
    assert scope['TRIGRAM_BLOCKING'] == parent['selection']['block_trigrams']
    assert scope['RUN_TEST_EVALUATION'] is False


def configure_e023(scope, config, reference, manifest, report, bundle):
    """Single-factor E022 follow-up: 20 epochs, from scratch, same frozen data."""
    validate_e022_reference(scope, config, reference, manifest, report, bundle)
    scope['EPOCHS'] = config['training']['epochs'] = 20
    config['execution']['reference_config_sha256'] = digest(run_file(reference, 'config.json'))
    config['execution']['change'] = {'training.epochs': {'from': 10, 'to': 20}}
    config['execution']['initialization'] = 'from scratch; no parent weights'
    config['execution']['target'] = 'dev macro ROUGE-1 F1 > 0.35; not guaranteed'


def paper_learning_rate(step, peak_lr=1e-4, warmup_steps=4000):
    """IJCS 52(4) paper, Eq. 6: update numbers are one-based, not epochs."""
    if type(step) is not int or step < 1 or type(warmup_steps) is not int or warmup_steps < 1:
        raise ValueError('step and warmup_steps must be positive integers')
    if not 0 < peak_lr < float('inf'):
        raise ValueError('peak_lr must be finite and positive')
    return peak_lr * min(step / warmup_steps, (warmup_steps / step) ** .5)


def configure_learning_rate(scope, config, reference, manifest, report, bundle, experiment):
    assert experiment in ('E024', 'E025')
    validate_e022_reference(scope, config, reference, manifest, report, bundle)
    scope['LEARNING_RATE'] = config['training']['lr'] = 1e-4
    change = {'training.lr': {'from': 3e-4, 'to': 1e-4}}
    if experiment == 'E025':
        schedule = {'method': 'linear-warmup-inverse-square-root', 'peak_lr': 1e-4,
                    'warmup_steps': 4000, 'step_unit': 'optimizer update',
                    'first_update': 1, 'apply': 'before optimizer.step; continuous across epochs',
                    'equation': 'peak_lr * min(step / warmup_steps, sqrt(warmup_steps / step))',
                    'source': 'https://www.iaeng.org/IJCS/issues_v52/issue_4/IJCS_52_4_16.pdf',
                    'source_equation': 6}
        config['training']['lr_schedule'] = schedule
        change['training.lr_schedule'] = {'from': 'constant', 'to': schedule}
        scope['paper_learning_rate'] = paper_learning_rate
    config['execution'].update(reference_config_sha256=digest(run_file(reference, 'config.json')),
                               change=change, initialization='from scratch; no parent weights',
                               comparison='E022' if experiment == 'E024' else 'E024; schedule only',
                               target='dev macro ROUGE-1 F1 > 0.35; not guaranteed')


def with_paper_schedule(training):
    """Inject only LR bookkeeping into frozen training; preserve model/data/RNG."""
    replacements = {
        'generator = torch.Generator().manual_seed(SEED)':
            'global_step = 0\nlr_trace = []\ngenerator = torch.Generator().manual_seed(SEED)',
        '        optimizer.step()':
            '        global_step += 1\n'
            '        schedule = config["training"]["lr_schedule"]\n'
            '        current_lr = paper_learning_rate(global_step, schedule["peak_lr"], schedule["warmup_steps"])\n'
            '        for group in optimizer.param_groups:\n'
            '            group["lr"] = current_lr\n'
            '        optimizer.step()\n'
            '        if global_step in (1, 1000, schedule["warmup_steps"] - 1, schedule["warmup_steps"], schedule["warmup_steps"] + 1) or batch_number == len(loader):\n'
            '            lr_trace.append({"step": global_step, "epoch": epoch, "batch": batch_number, "lr": current_lr})\n'
            '            print(f"LR step={global_step} epoch={epoch}: {current_lr:.12g}", flush=True)',
        '    history.append({"epoch": epoch, "train_loss": total_loss / total_nodes, **metrics})':
            '    history.append({"epoch": epoch, "train_loss": total_loss / total_nodes, **metrics,\n'
            '                    "optimizer_steps": global_step, "learning_rate": current_lr})\n'
            '    atomic_json(OUTPUT / "learning_rate_trace.json", lr_trace)',
    }
    for old, new in replacements.items():
        assert training.count(old) == 1, f'Frozen training hook changed: {old}'
        training = training.replace(old, new)
    return training


def make_relative_position_encoding(num_sentences, pos_dim=16):
    """Normalized sentence location in [0,1], not pairwise attention offsets."""
    import math
    import torch
    if type(num_sentences) is not int or num_sentences < 0:
        raise ValueError('num_sentences must be a nonnegative integer')
    if type(pos_dim) is not int or pos_dim < 2 or pos_dim % 2:
        raise ValueError('pos_dim must be a positive even integer >= 2')
    positions = torch.arange(num_sentences, dtype=torch.float32).unsqueeze(1) / max(num_sentences - 1, 1)
    frequencies = torch.exp(torch.arange(0, pos_dim, 2, dtype=torch.float32)
                            * -(math.log(10000.0) / pos_dim))
    pe = torch.empty(num_sentences, pos_dim, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(positions * frequencies)
    pe[:, 1::2] = torch.cos(positions * frequencies)
    return pe


def validate_e024_reference(scope, config, reference, manifest, report, bundle):
    """Validate the completed E024 protocol without consuming model RNG."""
    validate_e022_reference(scope, config, reference, manifest, report, bundle, 'E024')
    parent = json.loads((run_file(reference, 'config.json')).read_text(encoding='utf-8'))
    baseline = json.loads(json.dumps(config))
    baseline['execution'] = parent['execution']
    # Paths and installed package versions necessarily differ between machines.
    # All scientific configuration fields must still match exactly.
    if scope.get('EXPERIMENT_ID') in tuple(f'E{i:03d}' for i in range(41, 56)):
        for key in ('features', 'packages'):
            baseline[key] = parent[key]
    assert baseline == parent, 'Unexpected E024 configuration drift before position override'
    assert config['training']['lr'] == scope['LEARNING_RATE'] == 1e-4
    assert 'lr_schedule' not in config['training']
    assert scope['POSITION_DIM'] == 16 and scope['INPUT_DIM'] == 784
    assert config['position_encoding'] == {
        'method': 'sinusoidal', 'dim': 16, 'raw_input_dim': 768,
        'base': 10000.0, 'start_index': 0, 'scope': 'per-document'}
    torch = scope['torch']
    checkpoint = torch.load(run_file(reference, 'best.pt'), map_location='cpu', weights_only=True)
    summary = json.loads((run_file(reference, 'training_summary.json')).read_text())
    history = json.loads((run_file(reference, 'history.json')).read_text())
    assert checkpoint['epoch'] == summary['best_epoch']
    assert checkpoint['dev_metrics'] == summary['dev_metrics'] and checkpoint['config'] == parent
    assert summary['test_evaluated'] is parent['execution']['test_evaluated'] is False
    assert [h['epoch'] for h in history] == list(range(1, 11))
    assert max(h['rouge1_f1'] for h in history) == checkpoint['dev_metrics']['rouge1_f1']
    assert all(torch.isfinite(t).all() for t in checkpoint['state_dict'].values())
    # Do not instantiate a model here: preserve the initialization RNG stream.


def configure_relative_position(scope, config, reference, manifest, report, bundle):
    """E026 changes only the position coordinate relative to completed E024."""
    validate_e024_reference(scope, config, reference, manifest, report, bundle)
    old = config['position_encoding']
    config['position_encoding'] = dict(old, method='relative-sinusoidal',
        coordinate='sentence_index / max(num_sentences - 1, 1)',
        coordinate_range=[0.0, 1.0], coordinate_scale=1.0, singleton_coordinate=0.0)
    scope['make_position_encoding'] = make_relative_position_encoding
    config['execution'].update(reference_config_sha256=digest(run_file(reference, 'config.json')),
        change={'position_encoding': {'from': old, 'to': config['position_encoding']}},
        initialization='from scratch; no parent weights', comparison='E024; position coordinate only',
        target='dev macro ROUGE-1 F1 > 0.35; not guaranteed')


LEARNED_POSITION_ARCHITECTURE = 'residual-gcn-concat-layernorm-learned-position-v1'


def install_learned_position_model(scope):
    """Extend the frozen factory; position lookup remains inside autograd."""
    import copy
    torch = scope['torch']
    base_class, base_factory = scope['SentenceScorer'], scope['model_from_config']
    sinusoidal = scope['make_position_encoding']

    class LearnedPositionScorer(base_class):
        def __init__(self, model_config, num_embeddings):
            if type(num_embeddings) is not int or num_embeddings < 1:
                raise ValueError('num_embeddings must be a positive integer')
            # Same base initialization/order as E024; no extra random initialization.
            super().__init__(**model_config, variant='layernorm')
            self.position_embedding = torch.nn.Embedding.from_pretrained(
                sinusoidal(num_embeddings, 16), freeze=False)

        def forward(self, data):
            positions = getattr(data, 'sentence_position', None)
            if positions is None or positions.dtype != torch.long or positions.shape != (data.num_nodes,):
                raise ValueError('Expected one int64 sentence_position per node')
            if positions.numel() and bool((positions < 0).any()):
                raise ValueError('Negative sentence position')
            if data.x.ndim != 2 or data.x.shape[1] != 784:
                raise ValueError('Expected raw768 plus placeholder position16 inputs')
            # PyG Data implements shallow-copy storage isolation; do not mutate input.
            augmented = copy.copy(data)
            augmented.x = torch.cat([data.x[:, :768], self.position_embedding(
                positions.clamp_max(self.position_embedding.num_embeddings - 1))], dim=1)
            return super().forward(augmented)

    def model_from_config(saved):
        if saved['architecture'] != LEARNED_POSITION_ARCHITECTURE:
            return base_factory(saved)
        pe = saved['position_encoding']
        if pe['method'] != 'learned-absolute' or pe['dim'] != 16 or pe['overflow'] != 'clamp-to-final-training-bucket':
            raise ValueError('Unsupported learned position protocol')
        return LearnedPositionScorer(saved['model'], pe['num_embeddings'])

    scope['LearnedPositionScorer'] = LearnedPositionScorer
    scope['model_from_config'] = model_from_config


def configure_learned_position(scope, config, reference, manifest, report, bundle, train):
    """E027 table size is derived only from the frozen training cohort."""
    validate_e024_reference(scope, config, reference, manifest, report, bundle)
    if not train or any(example['graph'].num_nodes < 1 for example in train):
        raise ValueError('Cannot size learned position table from empty training documents')
    buckets = max(example['graph'].num_nodes for example in train)
    old = config['position_encoding']
    config['position_encoding'] = dict(old, method='learned-absolute', num_embeddings=buckets,
        sizing='max sentence count in training documents only',
        initialization='E024 absolute sinusoidal; base10000; trainable from first update',
        overflow='clamp-to-final-training-bucket', lookup='inside model forward',
        sentence_position='zero-based per-document; no PyG batch offset', additional_parameters=16 * buckets)
    config['architecture'] = scope['ARCHITECTURE'] = LEARNED_POSITION_ARCHITECTURE
    config['execution'].update(reference_config_sha256=digest(run_file(reference, 'config.json')),
        change={'position_encoding': {'from': old, 'to': config['position_encoding']}},
        initialization='from scratch; GCN initialization unchanged; no parent weights',
        comparison='E024; trainable absolute position16 only',
        target='dev macro ROUGE-1 F1 > 0.35; not guaranteed')
    install_learned_position_model(scope)


def with_learned_position_parameter_count(training):
    old = 'position_parameters = POSITION_DIM * HIDDEN_DIM * 2'
    assert training.count(old) == 1
    return training.replace(old, old + '\nposition_parameters += config["position_encoding"]["additional_parameters"]')


def configure_position32(scope, config, reference, manifest, report, bundle):
    """E028: standard fixed sinusoidal position32, all E024 settings retained."""
    validate_e024_reference(scope, config, reference, manifest, report, bundle)
    config['position_encoding']['dim'] = scope['POSITION_DIM'] = 32
    config['model']['input_dim'] = scope['INPUT_DIM'] = 800
    config['execution'].update(reference_config_sha256=digest(run_file(reference, 'config.json')),
        change={'position_encoding.dim': {'from': 16, 'to': 32},
                'model.input_dim': {'from': 784, 'to': 800}},
        initialization='from scratch; no parent weights', comparison='E024; fixed sinusoidal position dimension only',
        target='dev macro ROUGE-1 F1 > 0.35; not guaranteed')


def configure_e029(scope, config, reference, manifest, report, bundle):
    """E024 protocol on the original ordered factuality-ranked 50k cohort."""
    parent = json.loads((run_file(reference, 'config.json')).read_text(encoding='utf-8'))
    summary = json.loads((run_file(reference, 'training_summary.json')).read_text())
    history = json.loads((run_file(reference, 'history.json')).read_text())
    assert summary['status'] == 'completed' and summary['experiment'] == 'E024'
    assert summary['epochs'] == len(history) == 10 and summary['test_evaluated'] is False
    assert 'E024 TRAINING COMPLETED' in (run_file(reference, 'training.log')).read_text()
    full = json.loads((run_file(reference, 'split_manifest.json')).read_text())
    original_path = reference.parent / 'e019-layernorm-position16-s42/split_manifest.json'
    if not original_path.is_file():
        project_root = next((ancestor for ancestor in reference.parents
                             if (ancestor / 'AGENTS.md').is_file()), None)
        if project_root is not None:
            original_path = project_root / 'experiments/archive/E019/runs/s42/config/split_manifest.json'
    original = json.loads(original_path.read_text())
    assert manifest == original, 'Original ordered 50k cohort changed'
    assert len(manifest['train']) == config['train_documents'] == 50000
    assert manifest['dev'] == full['dev'] and len(manifest['dev']) == 10972
    assert set(manifest['train']).issubset(full['train'])
    assert report['split_manifest_sha256'] == config['split_manifest_sha256']
    assert parent['execution']['experiment'] == 'E024'
    for key in ('architecture', 'model', 'position_encoding', 'selection', 'oracle',
                'document_context', 'hidden_normalization', 'graph_policy', 'checkpoint_metric'):
        assert config[key] == parent[key], f'E024 protocol changed: {key}'
    scope['LEARNING_RATE'] = config['training']['lr'] = 1e-4
    for key, value in parent['training'].items():
        if key not in ('positive_labels', 'negative_labels', 'effective_pos_weight'):
            assert config['training'][key] == value, f'E024 training changed: {key}'
    assert config['training']['positive_labels'] == 93579
    assert config['training']['negative_labels'] == 502943
    assert config['training']['effective_pos_weight'] == 502943 / 93579
    for constant, key in (('EPOCHS', 'epochs'), ('BATCH_SIZE', 'batch_size'),
                          ('LEARNING_RATE', 'lr'), ('WEIGHT_DECAY', 'weight_decay'),
                          ('GRADIENT_CLIP', 'gradient_clip'), ('SEED', 'seed'),
                          ('PATIENCE', 'patience'), ('POS_WEIGHT', 'requested_pos_weight')):
        assert scope[constant] == config['training'][key], constant
    assert scope['RUN_TEST_EVALUATION'] is False
    assert scope['DROPOUT'] == .3 and scope['POSITION_DIM'] == 16
    config['execution'].update(reference_config_sha256=digest(run_file(reference, 'config.json')),
        change={'train_documents': {'from': 116663, 'to': 50000},
                'effective_pos_weight': {'from': parent['training']['effective_pos_weight'], 'to': 502943 / 93579}},
        initialization='from scratch; no parent weights',
        comparison='E024 data-size ablation; E019 learning-rate ablation')


def configure_e061(scope, config, reference, manifest, report, bundle):
    """E024 protocol on the full 193,702-document cohort (new lock, new bundle).

    Every E024 setting is kept; only the training cohort and the label-derived loss weight
    change. The first 116,663 train documents must equal the cohort E024 trained on, and
    dev/test membership must be unchanged.
    """
    from lock_training_dataset import load_locked_train_ids
    lock = Path(__file__).resolve().parents[3] / 'datasets/locks/liputan6_train_193702'
    load_locked_train_ids(lock, manifest_path=bundle / 'split_manifest.json')  # exact IDs, order, membership
    parent = json.loads((run_file(reference, 'config.json')).read_text(encoding='utf-8'))
    summary = json.loads((run_file(reference, 'training_summary.json')).read_text())
    history = json.loads((run_file(reference, 'history.json')).read_text())
    assert summary['status'] == 'completed' and summary['experiment'] == 'E024'
    assert summary['epochs'] == len(history) == 10 and summary['test_evaluated'] is False
    assert 'E024 TRAINING COMPLETED' in (run_file(reference, 'training.log')).read_text()
    full = json.loads((run_file(reference, 'split_manifest.json')).read_text())
    assert len(full['train']) == parent['train_documents'] == 116663
    assert manifest['train'][:len(full['train'])] == full['train'], 'E024 cohort is not the ordered prefix'
    assert manifest['dev'] == full['dev'] and manifest['test'] == full['test']
    assert len(manifest['train']) == config['train_documents'] == report['coverage']['train_documents'] == 193702
    assert len(set(manifest['train'])) == len(manifest['train'])
    assert report['bundle'] == 'liputan6_full_193702' and report['test_used_for_training'] is False
    assert report['split_manifest_sha256'] == config['split_manifest_sha256']
    assert parent['execution']['experiment'] == 'E024'
    for key in ('architecture', 'model', 'position_encoding', 'selection', 'oracle',
                'document_context', 'hidden_normalization', 'graph_policy', 'checkpoint_metric'):
        assert config[key] == parent[key], f'E024 protocol changed: {key}'
    scope['LEARNING_RATE'] = config['training']['lr'] = 1e-4
    for key, value in parent['training'].items():
        if key not in ('positive_labels', 'negative_labels', 'effective_pos_weight'):
            assert config['training'][key] == value, f'E024 training changed: {key}'
    for constant, key in (('EPOCHS', 'epochs'), ('BATCH_SIZE', 'batch_size'),
                          ('LEARNING_RATE', 'lr'), ('WEIGHT_DECAY', 'weight_decay'),
                          ('GRADIENT_CLIP', 'gradient_clip'), ('SEED', 'seed'),
                          ('PATIENCE', 'patience'), ('POS_WEIGHT', 'requested_pos_weight')):
        assert scope[constant] == config['training'][key], constant
    assert scope['RUN_TEST_EVALUATION'] is False
    assert scope['DROPOUT'] == .3 and scope['POSITION_DIM'] == 16
    config['execution'].update(reference_config_sha256=digest(run_file(reference, 'config.json')),
        lock_json_sha256=digest(lock / 'lock.json'), consumed_manifest_sha256=digest(bundle / 'split_manifest.json'),
        change={'train_documents': {'from': 116663, 'to': 193702},
                'effective_pos_weight': {'from': parent['training']['effective_pos_weight'],
                                         'to': config['training']['effective_pos_weight']}},
        initialization='from scratch; no parent weights',
        comparison='E024; training cohort only (full 193,702-document lock)')


def main(argv=None, shared_examples=None, load_only=False):
    """Run independently while optionally reusing verified, immutable CPU inputs."""
    stdout, stderr = sys.stdout, sys.stderr
    _main.completed_output = None
    try:
        return _main(argv, shared_examples, load_only)
    finally:
        streams = (sys.stdout, sys.stderr)
        sys.stdout, sys.stderr = stdout, stderr
        for stream in streams:
            if stream not in (stdout, stderr) and hasattr(stream, 'log'):
                if not stream.log.closed:
                    stream.log.close()
        if _main.completed_output is not None:  # logs are closed; sort into checkpoint/, metrics/, ...
            project_layout.organize_run(_main.completed_output)


def _main(argv=None, shared_examples=None, load_only=False):
    execution_start = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiment", choices=("E017", "E018", "E019", "E020", "E021", "E022", "E023", "E024", "E025", "E026", "E027", "E028", "E029", "E061") + STUDY_IDS, required=True)
    parser.add_argument('--challenger-record', type=Path, help='Frozen candidate-selection record (E040 only)')
    parser.add_argument('--reference-run', type=Path, help='Completed E022 for E023-E025; completed E024 for E026-E040')
    parser.add_argument("--labels", type=Path, help="Frozen canonical extractive_summary labels (E021 only)")
    parser.add_argument("--platform", choices=("local",), default="local")
    parser.add_argument('--adjacency-bundle', type=Path, help='Verified AMR similarity bundle replacing E024 adjacency only')
    parser.add_argument('--adjacency-metric', choices=('wlk', 'rematch-no-verbatlas'), default='wlk')
    parser.add_argument('--adjacency-reference-run', type=Path, help='Completed SMATCH E024 for adjacency-only protocol checks')
    args = parser.parse_args(argv)
    if args.adjacency_bundle is not None and (args.experiment != 'E024' or shared_examples is not None or load_only):
        parser.error('--adjacency-bundle supports independent E024 training only')
    if (args.adjacency_bundle is None) != (args.adjacency_reference_run is None):
        parser.error('--adjacency-bundle and --adjacency-reference-run must be used together')
    if args.adjacency_metric != 'wlk' and args.adjacency_bundle is None:
        parser.error('--adjacency-metric requires --adjacency-bundle')
    if (args.experiment in ('E023', 'E024', 'E025', 'E026', 'E027', 'E028', 'E029', 'E061') + STUDY_IDS) != (args.reference_run is not None):
        parser.error('--reference-run is required only for E023-E040')
    if (args.experiment == 'E040') != (args.challenger_record is not None):
        parser.error('--challenger-record is required only for E040')
    bundle, output = args.bundle, args.output
    if any((output / name).exists() for name in ("config.json", "best.pt", "config/config.json", "checkpoint/best.pt")):
        raise FileExistsError(f"Existing run is preserved: {output}. Choose a new output folder.")
    output.mkdir(parents=True, exist_ok=True)

    class Tee:
        def __init__(self, stream, log):
            self.stream, self.log = stream, log
        def write(self, text):
            self.stream.write(text)
            self.log.write(text)
            self.log.flush()
        def flush(self):
            self.stream.flush()
            if not self.log.closed:
                self.log.flush()
        def close(self):
            # Logging handlers can retain this non-owning wrapper until atexit.
            # The runner owns/closes its log; the console stream is not ours.
            if not self.log.closed:
                self.log.flush()
        def isatty(self):
            return False

    log = (output / "training.log").open("a", encoding="utf-8")
    sys.stdout, sys.stderr = Tee(sys.stdout, log), Tee(sys.stderr, log)
    report = json.loads((bundle / "bundle_manifest.json").read_text())
    for name, info in report["files"].items():
        if digest(bundle / name) != info["sha256"]:
            raise ValueError(f"Bundle checksum mismatch: {name}")
    nb = json.loads((bundle / "train_gcn.source.ipynb").read_text(encoding="utf-8"))
    cells = {cell["id"]: "".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "code"}
    scope = {"__name__": "__train_gcn__", "EXPERIMENT_ID_OVERRIDE": "SMOKE"}
    for cell in ("imports", "configuration", "data-helpers", "model-evaluation"):
        exec(compile(cells[cell], f"train_gcn.source.ipynb#{cell}", "exec"), scope)
    torch, np = scope["torch"], scope["np"]
    if not torch.cuda.is_available():
        raise RuntimeError("No GPU connected. Select a GPU runtime before starting full training.")
    assert scope["POSITION_DIM"] == 16 and scope["INPUT_DIM"] == 784
    manifest = json.loads((bundle / "split_manifest.json").read_text())
    if args.adjacency_bundle is not None:
        from lock_training_dataset import load_locked_train_ids
        load_locked_train_ids(manifest_path=bundle / 'split_manifest.json')
        from wlk_training_inputs import WLKInputs
        wlk = WLKInputs(args.adjacency_bundle, manifest)
        if wlk.metric != args.adjacency_metric:
            raise ValueError('Adjacency bundle metric differs from requested metric')
        print(f'{wlk.metric} archive/manifest fingerprints verified; validating source alignment per document', flush=True)
    else:
        wlk = None
    parent = json.loads((bundle / "parent_config.json").read_text())
    assert hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest() == report["split_manifest_sha256"]
    assert parent["oracle"] == scope["ORACLE_SETTINGS"]
    labels = None
    if args.experiment == "E021":
        if args.labels is None:
            raise ValueError('E021 requires --labels')
        labels = json.loads(args.labels.read_text(encoding='utf-8'))
        assert labels['method'] == 'canonical-extractive_summary' and labels['cap'] is None
        assert labels['split_manifest_sha256'] == report['split_manifest_sha256']
        for split in ('train', 'dev'):
            assert set(labels['splits'][split]) == set(manifest[split])
    elif args.labels is not None:
        raise ValueError('--labels is supported only for E021')
    assert not (set(manifest["train"]) & set(manifest["dev"]))
    assert not (set(manifest["test"]) & (set(manifest["train"]) | set(manifest["dev"])))
    variant = {"E017": "context", "E018": "concat", "E019": "layernorm", "E020": "gatv2"}.get(args.experiment, 'layernorm')
    scope.update(MODEL_VARIANT=variant, ARCHITECTURE=scope["ARCHITECTURES"][variant])
    parent_id = 'E019' if args.experiment in ('E021', 'E022') else 'E016'
    if args.experiment in ('E023', 'E024', 'E025'):
        parent_id = 'E022'
    if args.experiment in ('E026', 'E027', 'E028', 'E029', 'E061') + STUDY_IDS:
        parent_id = 'E024'
        scope['LEARNING_RATE'] = 1e-4
    scope.update(OUTPUT=output, EXPERIMENT_ID=args.experiment, PARENT_ID=parent_id,
                 FROZEN_RUN=bundle, DEVICE="cuda", RUN_TEST_EVALUATION=False)
    # Same seed/setup as the maintained notebook, after model-free data preparation.
    scope["random"].seed(scope["SEED"])
    np.random.seed(scope["SEED"])
    torch.manual_seed(scope["SEED"])
    torch.cuda.manual_seed_all(scope["SEED"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    examples = {}
    graph_statistics = {}
    if shared_examples is None:
        for split in ("train", "dev"):
            rows = {}
            stats = {"documents": 0, "possible_directed_edges": 0, "original_directed_edges": 0,
                     "retained_directed_edges": 0, "documents_without_inter_sentence_edges": 0,
                     "threshold_sum": 0.0}
            for part in report["parts"]:
                if part["split"] != split:
                    continue
                path = bundle / part["name"]
                print(f"Verifying/loading {part['name']}", flush=True)
                if path.stat().st_size != part["bytes"] or digest(path) != part["sha256"]:
                    raise ValueError(f"Part checksum mismatch: {path.name}")
                records = torch.load(path, map_location="cpu", weights_only=True)
                assert len(records) == part["documents"]
                for row in records:
                    doc_id = row["id"]
                    if doc_id in rows:
                        raise ValueError(f"Duplicate {split}/{doc_id}")
                    raw, a, sentences = row["embeddings"], row["adjacency"], row["sentences"]
                    n = len(sentences)
                    assert raw.shape == (n, 768) and a.shape == (n, n)
                    if wlk is not None:
                        a = torch.from_numpy(wlk.matrix(split, doc_id, sentences))
                    if args.experiment == "E018":
                        from smatch_adaptive import threshold_smatch
                        original_edges = int(a.count_nonzero()) - int(a.diag().count_nonzero())
                        a, detail = threshold_smatch(a)
                        stats["documents"] += 1
                        stats["possible_directed_edges"] += n * (n - 1)
                        stats["original_directed_edges"] += original_edges
                        stats["retained_directed_edges"] += detail["retained_directed_edges"]
                        stats["documents_without_inter_sentence_edges"] += detail["retained_directed_edges"] == 0
                        stats["threshold_sum"] += detail["threshold"]
                    signature = hashlib.sha256(json.dumps(
                        {"sentences": sentences, "reference": row["reference"], "settings": parent["oracle"]},
                        ensure_ascii=False, sort_keys=True).encode()).hexdigest()
                    assert signature == row["oracle_signature"]
                    gold = row['gold']
                    if labels is not None:
                        label = labels['splits'][split][doc_id]
                        assert label['sentences'] == n and label['source_signature'] == signature
                        gold = label['gold']
                        assert isinstance(gold, list) and all(type(i) is int and 0 <= i < n for i in gold)
                        assert gold == sorted(set(gold))
                    pe = (make_relative_position_encoding(n, 16) if args.experiment == 'E026'
                          else scope["make_position_encoding"](n, 32 if args.experiment == 'E028' else 16))
                    edges = a.nonzero(as_tuple=False).t().contiguous()
                    y = torch.zeros(n, dtype=torch.float32)
                    y[gold] = 1
                    graph = scope["Data"](x=torch.cat([raw, pe], dim=-1), edge_index=edges,
                                          edge_weight=a[edges[0], edges[1]], y=y)
                    if args.experiment == 'E027':
                        # Attribute name intentionally avoids 'index': PyG must not offset it.
                        graph.sentence_position = torch.arange(n, dtype=torch.long)
                    rows[doc_id] = {"id": doc_id, "graph": graph, "sentences": sentences,
                                    "reference": row["reference"], "gold": gold}
                del records
            assert set(rows) == set(manifest[split])
            examples[split] = [rows[doc_id] for doc_id in manifest[split]]
            if args.experiment == "E018":
                stats["mean_document_threshold"] = stats.pop("threshold_sum") / stats["documents"]
                graph_statistics[split] = stats
    else:
        if args.experiment not in STUDY_IDS:
            raise ValueError('Shared inputs are supported only for the E024 study')
        assert shared_examples['bundle_sha256'] == digest(bundle / 'bundle_manifest.json')
        assert shared_examples['manifest'] == manifest
        # Copy graph containers so sparse edges never leak between experiments.
        import copy
        examples = {split: [dict(e, graph=copy.copy(e['graph']))
                            for e in shared_examples['examples'][split]]
                    for split in ('train', 'dev')}
    if wlk is not None:
        wlk_receipt = wlk.finish(output)
        wlk.close()
    if load_only:
        if args.experiment not in STUDY_IDS or shared_examples is not None:
            raise ValueError('Load shared study data once from the original bundle')
        return dict(examples=examples, manifest=manifest,
                    bundle_sha256=digest(bundle / 'bundle_manifest.json'))
    train, validation = examples["train"], examples["dev"]
    positive = sum(int(e["graph"].y.sum()) for e in train)
    negative = sum(e["graph"].num_nodes for e in train) - positive
    if args.experiment in EXPANDED_IDS:
        if args.experiment == 'E061':
            assert report['bundle'] == 'liputan6_full_193702'
        else:
            assert report['experiment'] == 'E022' and report['parent'] == 'E019'
        assert len(train) == report['coverage']['train_documents'] > parent['train_documents']
        assert positive == report['train_labels']['positive'] > 0
        assert negative == report['train_labels']['negative'] > 0
    elif labels is None:
        assert (positive, negative) == (93579, 502943)
    else:
        assert positive == labels['statistics']['train']['positive'] > 0
        assert negative == labels['statistics']['train']['negative'] > 0
    config = json.loads(json.dumps(parent))
    config["architecture"] = scope["ARCHITECTURE"]
    config["model"]["input_dim"] = 784
    config["position_encoding"] = scope["position_encoding_config"]()
    if args.experiment in EXPANDED_IDS:
        config['train_documents'] = len(train)
        config['split_manifest_sha256'] = report['split_manifest_sha256']
        config['training_selection'] = report['coverage']['selection']
        config['score_column'] = None
        config['factuality_csv'] = 'not used for E022 selection; parent cohort retained as subset'
        config['training'].update(positive_labels=positive, negative_labels=negative,
                                  effective_pos_weight=negative / positive)
    if labels is not None:
        config['oracle'] = {'algorithm': 'canonical-extractive_summary', 'max_sentences': None,
                            'index_base': 0, 'sentence_order': 'source', 'labels_sha256': digest(args.labels)}
        config['training'].update(positive_labels=positive, negative_labels=negative,
                                  effective_pos_weight=negative / positive)
        (output / 'builtin_labels.json').write_bytes(args.labels.read_bytes())
        scope['atomic_json'](output / 'label_statistics.json', labels['statistics'])
    config["packages"] = {name: scope["version"](name) for name in parent["packages"]}
    # Portable data replaces local paths, without changing cohort/label/model settings.
    config["features"] = {s: [str(bundle / p["name"]) for p in report["parts"] if p["split"] == s]
                          for s in ("train", "dev")}
    config["source_root"] = "canonical text packed in verified bundle"
    config["adjacency_root"] = "SMATCH matrices packed in verified bundle"
    config["train_amr_db"] = "exact indices checked locally before packaging"
    config["factuality_csv"] = "SHA-256 verified locally before packaging"
    if args.experiment in EXPANDED_IDS:
        config['factuality_csv'] = 'not used for E022 selection; parent cohort retained as subset'
    config["execution"] = {"experiment": args.experiment, "parent": parent_id, "platform": args.platform, "test_evaluated": False,
                           "checkpoint_policy": "best.pt only",
                           "runner_sha256": digest(Path(__file__)),
                           "bundle_manifest_sha256": digest(bundle / "bundle_manifest.json")}
    config["document_context"] = {"enabled": variant == "context", "pooling": "per-document mean of concatenated h1/h2", "head_input_dim": 1024 if variant == "context" else 512}
    config["hidden_normalization"] = {"enabled": variant == "layernorm", "method": "LayerNorm", "eps": 1e-5,
                                      "placement": "conv1 before ReLU; conv2 plus residual before dropout"}
    if variant == "gatv2":
        config["attention"] = {"operator": "GATv2Conv", "heads": 4, "channels_per_head": 64,
                               "concat": True, "share_weights": True, "edge_dim": 1,
                               "edge_features": "original SMATCH score", "attention_dropout": 0.0,
                               "self_loop_fill_value": 1.0, "negative_slope": 0.2, "residual": False}
    config["graph_policy"] = {"method": "smatch-mean-plus-population-std",
                              "scope": "per-document unique off-diagonal pairs, including zeros",
                              "comparison": "strict >", "std_correction": 0,
                              "retained_weights": "unchanged", "self_loops": "added by GCN"}
    if args.experiment != "E018":
        config["graph_policy"] = {"method": "stored-smatch"}
    if args.experiment == 'E022':
        for key in ('architecture', 'model', 'position_encoding', 'selection', 'oracle',
                    'document_context', 'hidden_normalization', 'graph_policy'):
            assert config[key] == parent[key], f'E019 protocol changed: {key}'
        for key in ('epochs', 'batch_size', 'lr', 'weight_decay', 'gradient_clip',
                    'requested_pos_weight', 'patience', 'seed'):
            assert config['training'][key] == parent['training'][key], f'E019 optimization changed: {key}'
    if args.experiment == 'E021' and args.platform == 'local':
        reference = json.loads((Path(__file__).resolve().parents[3] /
            'experiments/archive/E019/runs/s42/config/config.json').read_text(encoding='utf-8'))
        for key in ('architecture', 'model', 'position_encoding', 'selection',
                    'document_context', 'hidden_normalization', 'graph_policy'):
            assert config[key] == reference[key], f'E019 configuration changed: {key}'
        for key in ('epochs', 'batch_size', 'lr', 'weight_decay', 'gradient_clip',
                    'requested_pos_weight', 'patience', 'seed'):
            assert config['training'][key] == reference['training'][key], f'E019 training changed: {key}'
    if args.experiment == 'E023':
        configure_e023(scope, config, args.reference_run, manifest, report, bundle)
        (output / 'reference_config.json').write_bytes((run_file(args.reference_run, 'config.json')).read_bytes())
    if args.experiment in ('E024', 'E025'):
        configure_learning_rate(scope, config, args.reference_run, manifest, report, bundle, args.experiment)
        (output / 'reference_config.json').write_bytes((run_file(args.reference_run, 'config.json')).read_bytes())
    if args.experiment == 'E026':
        config['training']['lr'] = scope['LEARNING_RATE']
        configure_relative_position(scope, config, args.reference_run, manifest, report, bundle)
        (output / 'reference_config.json').write_bytes((run_file(args.reference_run, 'config.json')).read_bytes())
    if args.experiment == 'E027':
        config['training']['lr'] = scope['LEARNING_RATE']
        configure_learned_position(scope, config, args.reference_run, manifest, report, bundle, train)
        (output / 'reference_config.json').write_bytes((run_file(args.reference_run, 'config.json')).read_bytes())
        buckets = config['position_encoding']['num_embeddings']
        scope['atomic_json'](output / 'position_table_statistics.json', {
            'num_embeddings': buckets, 'additional_parameters': 16 * buckets,
            'sizing_split': 'train only', 'overflow': 'clamp-to-final-training-bucket',
            'splits': {split: {
                'documents': len(examples[split]),
                'overflow_documents': sum(e['graph'].num_nodes > buckets for e in examples[split]),
                'overflow_sentences': sum(max(e['graph'].num_nodes - buckets, 0) for e in examples[split])
            } for split in ('train', 'dev')}})
        print(f'Learned position table: {buckets} x 16; parameters={534273 + 16 * buckets}; training-only sizing', flush=True)
    if args.experiment == 'E028':
        config['training']['lr'] = scope['LEARNING_RATE']
        configure_position32(scope, config, args.reference_run, manifest, report, bundle)
        (output / 'reference_config.json').write_bytes((run_file(args.reference_run, 'config.json')).read_bytes())
    if args.experiment == 'E029':
        configure_e029(scope, config, args.reference_run, manifest, report, bundle)
        (output / 'reference_config.json').write_bytes((run_file(args.reference_run, 'config.json')).read_bytes())
    if args.experiment == 'E061':
        config['training']['lr'] = scope['LEARNING_RATE']
        configure_e061(scope, config, args.reference_run, manifest, report, bundle)
        (output / 'reference_config.json').write_bytes((run_file(args.reference_run, 'config.json')).read_bytes())
    if args.experiment in STUDY_IDS:
        from gcn_study_variants import configure
        config['training']['lr'] = scope['LEARNING_RATE']
        validate_e024_reference(scope, config, args.reference_run, manifest, report, bundle)
        scope['study_digest'] = digest
        configure(scope, config, args.reference_run, manifest, args.experiment, examples, args.challenger_record)
        if int(args.experiment[1:]) >= 41:
            from gcn_study_variants import preflight
            preflight(scope, config, examples)
            print('GPU preflight passed: largest document and full batches', flush=True)
        (output / 'gcn_study_variants.py').write_bytes(Path(__file__).with_name('gcn_study_variants.py').read_bytes())
        (output / 'reference_config.json').write_bytes((run_file(args.reference_run, 'config.json')).read_bytes())
        config['execution']['variants_sha256'] = digest(Path(__file__).with_name('gcn_study_variants.py'))
    if args.experiment == "E018":
        graph_source = project_layout.script_file("smatch_adaptive.py", __file__)
        config["graph_policy"]["implementation_sha256"] = digest(graph_source)
        (output / graph_source.name).write_bytes(graph_source.read_bytes())
        scope["atomic_json"](output / "graph_statistics.json", graph_statistics)
    if wlk is not None:
        reference = args.adjacency_reference_run
        original = json.loads((run_file(reference, 'config.json')).read_text())
        summary = json.loads((run_file(reference, 'training_summary.json')).read_text())
        if (summary['status'] != 'completed' or summary['experiment'] != 'E024'
                or original['graph_policy'] != {'method': 'stored-smatch'}
                or json.loads((run_file(reference, 'split_manifest.json')).read_text()) != manifest
                or original['execution']['bundle_manifest_sha256'] != digest(bundle / 'bundle_manifest.json')):
            raise ValueError('Invalid original E024 adjacency comparison reference')
        for key in ('architecture', 'model', 'position_encoding', 'selection', 'oracle',
                    'document_context', 'hidden_normalization', 'training', 'checkpoint_metric',
                    'train_documents', 'split_manifest_sha256', 'training_selection', 'score_column'):
            if config[key] != original[key]:
                raise ValueError(f'E024 adjacency-only protocol drift: {key}')
        (output / 'e024_smatch_reference_config.json').write_bytes((run_file(reference, 'config.json')).read_bytes())
        config['adjacency_root'] = str(args.adjacency_bundle.resolve())
        config['graph_policy'] = {'method': f'stored-{wlk.metric}',
                                  'kernel_policy': wlk.report['policy'], 'self_loops': 'added by GCN'}
        if wlk.metric == 'wlk':
            config['graph_policy']['iterations'] = wlk.report['iterations']
        config['execution'].update(adjacency_intervention=f'SMATCH replaced by {wlk.metric}; other E024 settings retained',
                                    consumed_manifest_sha256=wlk_receipt['manifest_sha256'])
        config['execution'][f'{wlk.prefix}_consumption'] = wlk_receipt
        config['execution'].update(comparison='Completed E024 SMATCH; adjacency only',
            adjacency_reference_run=str(reference.resolve()),
            adjacency_reference_config_sha256=digest(run_file(reference, 'config.json')))
        config['execution']['change']['graph_policy'] = {'from': 'stored-smatch', 'to': config['graph_policy']}
        helper = project_layout.script_file('wlk_training_inputs.py', __file__)
        config['execution'][f'{wlk.prefix}_loader_sha256'] = digest(helper)
        (output / helper.name).write_bytes(helper.read_bytes())
        config['execution'][f'{wlk.prefix}_loader_dependencies'] = {}
        for name in ('build_wlk_adjacency.py', 'lock_training_dataset.py'):
            source = project_layout.script_file(name, __file__)
            config['execution'][f'{wlk.prefix}_loader_dependencies'][name] = digest(source)
            (output / name).write_bytes(source.read_bytes())
        config['execution']['hardware_settings'] = {
            'gpu': torch.cuda.get_device_name(), 'cuda': torch.version.cuda,
            'cudnn_version': torch.backends.cudnn.version(),
            'cudnn_benchmark': torch.backends.cudnn.benchmark,
            'cudnn_deterministic': torch.backends.cudnn.deterministic,
            'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
            'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
            'torch_num_threads': torch.get_num_threads(),
            'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
        }
    scope.update(train=train, validation=validation, config=config,
                 pos_weight=torch.tensor(negative / positive, dtype=torch.float32, device="cuda"))
    for name, value in (("config.json", config), ("split_manifest.json", manifest),
                        ("bundle_manifest.json", report)):
        scope["atomic_json"](output / name, value)
    (output / "train_gcn.source.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    (output / "train_gcn.py").write_bytes(Path(__file__).read_bytes())
    training = cells["training"]
    # Frozen GATv2 uses share_weights=True: its first projection is counted
    # once, plus the skip projection, exactly as for GCN (not three times).
    old_position_count = 'POSITION_DIM * HIDDEN_DIM * (3 if MODEL_VARIANT == "gatv2" else 2)'
    assert training.count(old_position_count) == 1
    training = training.replace(old_position_count, 'POSITION_DIM * HIDDEN_DIM * 2')
    last_save = '    atomic_checkpoint(OUTPUT / "last.pt", checkpoint)\n'
    assert training.count(last_save) == 1
    training = training.replace(last_save, "")
    if wlk is not None and digest(run_file(args.adjacency_reference_run, 'executed_training.py')) != hashlib.sha256(training.encode('utf-8')).hexdigest():
        # Historical Windows files may use CRLF; source semantics must still be identical.
        if (run_file(args.adjacency_reference_run, 'executed_training.py')).read_text(encoding='utf-8') != training:
            raise ValueError('Training loop differs from original E024')
    (output / "executed_training.py").write_text(training, encoding="utf-8")
    if args.experiment == 'E025':
        training = with_paper_schedule(training)
        (output / "executed_training.py").write_text(training, encoding="utf-8")
    if args.experiment == 'E027':
        training = with_learned_position_parameter_count(training)
        (output / "executed_training.py").write_text(training, encoding="utf-8")
    if args.experiment in STUDY_IDS:
        from gcn_study_variants import transform_training
        training = transform_training(training)
        (output / 'executed_training.py').write_text(training, encoding='utf-8')
    print(f"Ready: train={len(train)}, dev={len(validation)}, GPU={torch.cuda.get_device_name()}; best.pt only", flush=True)
    training_cell_start = time.monotonic()
    exec(compile(training, "executed_training.py", "exec"), scope)
    training_cell_finish = time.monotonic()
    best = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    scope["atomic_json"](output / "training_summary.json", {
        "status": "completed", "experiment": args.experiment, "parent": parent_id,
        "epochs": len(scope["history"]), "best_epoch": best["epoch"],
        "dev_metrics": best["dev_metrics"], "parameters": scope["parameter_count"],
        "test_evaluated": False, "checkpoint_policy": "best.pt only"})
    assert not (output / "last.pt").exists()
    scope['atomic_json'](output / 'execution_timing.json', {
        'setup_seconds': training_cell_start - execution_start,
        'training_cell_seconds': training_cell_finish - training_cell_start,
        'post_training_seconds': time.monotonic() - training_cell_finish,
        'worker_total_seconds': time.monotonic() - execution_start,
        'scope': 'main entry through saved completion summary; includes verification/loading, model initialization, training/dev and checkpoint writes; excludes process startup/imports',
        'training_resources_scope': 'training/dev/checkpoint loop after model initialization; excludes input setup'})
    print(f"{args.experiment} TRAINING COMPLETED; results saved to {output}", flush=True)
    _main.completed_output = output


if __name__ == "__main__":
    main()
