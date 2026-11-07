"""Shared layout helpers for scripts/liputan6 and for experiment run folders.

Scripts are grouped into data/, graphs/, flag/ and gcn/ but still import each other by bare
module name (`import lock_training_dataset`), so the same files also work when copied flat into a
run's frozen `source/` folder or an input bundle. Each script that needs a module from another
group starts with:

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import project_layout; project_layout.add_script_dirs()

Run folders (experiments/E###/runs/<variant>/) use a fixed layout:

    checkpoint/   *.pt
    config/       config.json, manifests, locks, receipts
    inputs/       input checks, label/graph statistics, oracle cache
    metrics/      dev/test metrics, history, summaries, timing
    predictions/  *predictions*.jsonl(.gz), logits
    logs/         *.log
    source/       frozen code copies (executed_training.py, *.source.ipynb, ...)

Use `run_file(run_dir, name)` instead of `run_dir / name` for files inside a run folder.
"""
import fnmatch
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT_GROUPS = ("data", "graphs", "flag", "gcn")

CATEGORY_RULES = [  # first match wins; keep identical to tools/maintenance/reorganize_experiments.py
    ("checkpoint", ["*.pt"]),
    ("logs", ["*.log"]),
    ("source", ["*.py", "*.ipynb", "*.ps1", "*_snapshot", "source_hashes.json", "source_manifest.json"]),
    ("predictions", ["*predictions*.jsonl", "*predictions*.jsonl.gz", "best_logits.json"]),
    ("inputs", ["oracle_cache", "*_input_errors.json", "*_input_identity.json", "missing_*", "train_amr_*.csv",
                "selected_train_factuality.csv", "builtin_labels.json", "sentence_labels.json", "*_build_report.json",
                "*_statistics.json", "comparison_inputs.json"]),
    ("config", ["config.json", "*config.json", "model_parameters.json", "bundle_manifest.json", "*split_manifest.json",
                "split.json", "*_lock.json", "*_consumption.json", "launch_receipt.json", "study_manifest.json",
                "experiment.json", "frozen_cohort.json", "download_provenance.json", "provenance.json"]),
    ("metrics", ["*metrics*.json", "*metrics*.npy", "history.json", "*summary.json", "execution_timing.json",
                 "training_resources.json", "*evaluation.json", "test_rouge*.json", "*comparison*.json",
                 "comparison*.md", "run_status.json", "*diagnostics.json", "learning_rate_trace.json"]),
]


def add_script_dirs():
    """Put every script group folder on sys.path (no-op for groups that do not exist, e.g. in a flat copy)."""
    for group in SCRIPT_GROUPS:
        folder = str(HERE / group)
        if (HERE / group).is_dir() and folder not in sys.path:
            sys.path.append(folder)


def script_file(name, near):
    """Path of script `name`: next to `near` (flat copies) or in any script group folder."""
    candidate = Path(near).resolve().with_name(name)
    if candidate.exists():
        return candidate
    for group in SCRIPT_GROUPS:
        if (HERE / group / name).exists():
            return HERE / group / name
    raise FileNotFoundError(name)


def category(name):
    """Sub-folder for a run file name, or None if the name is not a known run file."""
    for folder, patterns in CATEGORY_RULES:
        if any(fnmatch.fnmatch(name, pattern) for pattern in patterns):
            return folder
    return None


def organize_run(run_dir):
    """Move a finished run's flat files into the category sub-folders. Idempotent.

    Called by the trainers after training (the frozen training notebook writes flat files).
    Unknown names and nested sub-run folders stay where they are. A flat file whose categorized
    twin already exists is removed only if both are byte-identical; otherwise this raises.
    """
    run_dir = Path(run_dir)
    categories = {folder for folder, _ in CATEGORY_RULES}
    moved = []
    for entry in sorted(run_dir.iterdir()):
        if entry.name in categories or entry.name == "README.md" or entry.name.startswith("."):
            continue
        if entry.is_dir() and ((entry / "best.pt").exists() or (entry / "checkpoint").is_dir()):
            continue  # nested sub-run
        folder = category(entry.name)
        if folder is None:
            continue
        target = run_dir / folder / entry.name
        target.parent.mkdir(exist_ok=True)
        if target.exists():
            if entry.is_file() and target.is_file() and entry.read_bytes() == target.read_bytes():
                entry.unlink()
                continue
            raise FileExistsError(f"{entry} and {target} both exist and differ")
        entry.replace(target)
        moved.append(f"{folder}/{entry.name}")
    return moved


def run_files(run_dir):
    """{relative path: Path} of a run's own files: top level plus one level inside each category folder
    (e.g. 'config/config.json'). Deeper trees such as inputs/oracle_cache/ are not listed."""
    run_dir = Path(run_dir)
    found = {}
    for entry in sorted(run_dir.iterdir()):
        if entry.is_file():
            found[entry.name] = entry
        elif entry.name in {folder for folder, _ in CATEGORY_RULES}:
            for child in sorted(entry.iterdir()):
                if child.is_file():
                    found[f"{entry.name}/{child.name}"] = child
    return found


def experiment_dir(root, experiment):
    """experiments/<id>, or experiments/archive/<id> once the experiment has been retired."""
    active = Path(root) / 'experiments' / experiment
    archived = Path(root) / 'experiments' / 'archive' / experiment
    return archived if not active.exists() and archived.exists() else active


def run_file(run_dir, name):
    """Path of `name` inside a run folder.

    Returns the flat path if that file already exists there (older/unmigrated folders, input bundles)
    or the name is not a run file; otherwise <run_dir>/<category>/<name>, creating the sub-folder when
    the run folder exists.
    """
    run_dir = Path(run_dir)
    flat = run_dir / name
    parts = Path(name).parts
    if len(parts) > 1 and not flat.exists() and parts[0] not in {f for f, _ in CATEGORY_RULES}:
        # 'E059-learned-late-position/best.pt' recorded relative to a study folder: resolve in the sub-run
        return run_file(run_dir.joinpath(*parts[:-1]), parts[-1])
    folder = category(Path(name).name)
    if flat.exists() or folder is None:
        return flat
    path = run_dir / folder / name
    if run_dir.is_dir():
        path.parent.mkdir(parents=True, exist_ok=True)
    return path
