"""Run E008–E015 sequentially using frozen copies of the maintained notebook.

No training implementation is duplicated here. Each worker executes notebook
cells in a fresh generate_amr process. An unsuccessful/partial run stops the
queue; --resume skips only independently verified successful runs.
"""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/liputan6
import project_layout  # noqa: E402
project_layout.add_script_dirs()
from project_layout import run_file  # noqa: E402


ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / "experiments/archive/E008/history/e008-e015-study-controller"
NOTEBOOK = ROOT / "notebooks/liputan6/local/train_gcn.ipynb"
REFERENCE = ROOT / "experiments/archive/E007/runs/s42"
CONTROL = ROOT / "experiments/archive/E004/runs/s42"
IDS = tuple(f"E{i:03d}" for i in range(8, 16))
PARAMETERS = {"E008": 525057, "E009": 525057, "E010": 525057,
              "E011": 526081, "E012": 590593, "E013": 526593, "E014": 525057}
METRICS = ("rouge1_f1", "rouge2_f1", "rougeL_f1")
MARKER = "TRAINING NOTEBOOK COMPLETED"
DOC_BEGIN = "<!-- E008-E015:BEGIN -->"
DOC_END = "<!-- E008-E015:END -->"


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@contextmanager
def exclusive_lock(path):
    """OS lock is released on process exit; an existing file is not a stale lock."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Another process holds {path}") from exc
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


def notebook_scope(path, experiment="SMOKE", cells=("imports", "configuration")):
    scope = {"__name__": "__experiment_notebook__", "EXPERIMENT_ID_OVERRIDE": experiment}
    for cell in read(path)["cells"]:
        if cell["cell_type"] == "code" and cell["id"] in cells:
            execute_cell(cell, scope, path)
    return scope


def execute_cell(cell, scope, path):
    exec(compile("".join(cell["source"]), str(path) + "#" + cell["id"], "exec"), scope)


def run_path(experiment, scope):
    return project_layout.experiment_dir(ROOT, experiment) / "runs" / "s42"  # preset directory = pre-2026-10-29 name


def validate_completed(directory, new_run=True):
    import torch
    summary = read(run_file(directory, "training_summary.json"))
    history = read(run_file(directory, "history.json"))
    config = read(run_file(directory, "config.json"))
    if summary.get("status") != "completed" or len(history) != 10:
        raise ValueError(f"Incomplete run: {directory}")
    if [row["epoch"] for row in history] != list(range(1, 11)):
        raise ValueError("Invalid epoch sequence")
    if MARKER not in (run_file(directory, "training.log")).read_text(encoding="utf-8-sig", errors="replace"):
        raise ValueError(f"Completion marker missing: {directory}")
    best = history[0]
    for row in history[1:]:
        if row["rouge1_f1"] > best["rouge1_f1"] + 1e-12:
            best = row
    checkpoint = torch.load(run_file(directory, "best.pt"), map_location="cpu", weights_only=True)
    if checkpoint["epoch"] != best["epoch"] or checkpoint["epoch"] != summary["best_epoch"]:
        raise ValueError("Checkpoint epoch does not match selection rule")
    if checkpoint["config"] != config or checkpoint["dev_metrics"] != summary["dev_metrics"]:
        raise ValueError("Checkpoint, config, and summary disagree")
    if checkpoint["architecture"] != config["architecture"]:
        raise ValueError("Checkpoint architecture/config mismatch")
    for name in METRICS:
        if checkpoint["dev_metrics"][name] != best[name] or not math.isfinite(best[name]):
            raise ValueError("Best-checkpoint metrics disagree with history")
    if not all(torch.isfinite(tensor).all().item() for tensor in checkpoint["state_dict"].values()):
        raise ValueError("Checkpoint has nonfinite weights")
    for split in ("train", "dev"):
        if read(run_file(directory, f"{split}_input_errors.json")):
            raise ValueError(f"Input errors in {directory}")
    if summary.get("test_evaluated") is not False or (run_file(directory, "test_metrics.json")).exists():
        raise ValueError("Unexpected test evaluation")
    manifest = read(run_file(directory, "split_manifest.json"))
    if hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest() != config["split_manifest_sha256"]:
        raise ValueError("Manifest hash mismatch")
    if new_run:
        if manifest != read(run_file(REFERENCE, "split_manifest.json")):
            raise ValueError("New run changed cohort")
        rows = [json.loads(line) for line in (run_file(directory, "dev_predictions.jsonl")).read_text(encoding="utf-8").splitlines()]
        if [row["id"] for row in rows] != manifest["dev"]:
            raise ValueError("Dev prediction ID/order mismatch")
        for row in rows:
            indices = row["selected_sentences"]
            if indices != sorted(set(indices)) or not 1 <= len(indices) <= 2:
                raise ValueError("Invalid selected sentence indices/count")
            if not all(type(i) is int and 0 <= i < row["sentence_count"] for i in indices):
                raise ValueError("Prediction index out of bounds")
        for name in METRICS:
            if abs(sum(row[name] for row in rows) / len(rows) - summary["dev_metrics"][name]) > 1e-10:
                raise ValueError("Per-document ROUGE does not reproduce summary")
        if not read(run_file(directory, "parent_comparison.json"))["passed"]:
            raise ValueError("Parent configuration check did not pass")
        if digest(run_file(directory, "train_gcn.source.ipynb")) != read(run_file(directory, "experiment.json"))["notebook_sha256"]:
            raise ValueError("Run notebook snapshot changed")
    summary["parameters"] = sum(t.numel() for t in checkpoint["state_dict"].values())
    return summary


def choose_challenger(candidates):
    """Candidates: dictionaries with experiment, parameters, and dev_metrics."""
    maximum = max(row["dev_metrics"]["rouge1_f1"] for row in candidates)
    tied = [row for row in candidates if maximum - row["dev_metrics"]["rouge1_f1"] <= 1e-12]
    return min(tied, key=lambda row: (row["parameters"], row["experiment"]))


def freeze_challenger(scope):
    candidates = []
    for experiment, directory in [("E004", CONTROL)] + [(e, run_path(e, scope)) for e in IDS[:6]]:
        summary = validate_completed(directory, new_run=experiment != "E004")
        candidates.append(dict(summary, experiment=experiment, run_dir=str(directory),
                               config=read(run_file(directory, "config.json"))))
    choice = choose_challenger(candidates)
    target = STUDY / "challenger.json"
    if target.exists():
        frozen = read(target)
        if any(frozen[key] != choice[key] for key in ("experiment", "config", "run_dir", "parameters")):
            raise ValueError("Previously frozen challenger disagrees with verified candidates")
        return frozen
    if any(run_path(e, scope).exists() for e in ("E014", "E015")):
        raise ValueError("Seed-123 output exists before challenger was frozen")
    choice["frozen_at"] = now()
    choice["selection_rule"] = "best seed-42 dev R1; epsilon 1e-12; fewer parameters then lower ID"
    write(target, choice)
    print(f"FROZEN CHALLENGER: {choice['experiment']}", flush=True)
    return choice


def record_results(state):
    """Replace only the study's explicitly managed Markdown block."""
    lines = [DOC_BEGIN, "", "## E008–E015 sequential execution", "",
             f"Queue status: **{state['status']}**. Updated (UTC): {state['updated_at']}.", "",
             "| ID | Change | Status | Best epoch | Dev R1 | Dev R2 | Dev RL |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    changes = ["No inter-sentence edges", "LR 1e-4", "Positive weight 1", "LayerNorm",
               "Document context", "GATv2 + SMATCH", "E007, seed 123", "Frozen challenger, seed 123"]
    for experiment, change in zip(IDS, changes):
        item = state["experiments"].get(experiment, {"status": "queued"})
        result = item.get("summary")
        values = ([str(result["best_epoch"])] + [f"{100*result['dev_metrics'][k]:.4f}" for k in METRICS]
                  if result else ["—"] * 4)
        lines.append("| " + " | ".join([experiment, change, item["status"], *values]) + " |")
    if state.get("error"):
        lines.extend(["", "Failure: " + state["error"].replace("\n", " ")])
    if (STUDY / "challenger.json").exists():
        choice = read(STUDY / "challenger.json")
        lines.extend(["", f"E015 parent frozen before E014: **{choice['experiment']}**; "
                      f"LR {choice['config']['training']['lr']}, architecture {choice['config']['architecture']}."])
    if (STUDY / "seed_comparison.json").exists():
        comparison = read(STUDY / "seed_comparison.json")
        lines.extend(["", "Two-seed comparison (ROUGE points):", "",
                      "| Metric | E007 mean | Challenger mean | Delta seed 42 | Delta seed 123 |",
                      "| --- | ---: | ---: | ---: | ---: |"])
        for key, result in comparison["metrics"].items():
            lines.append(f"| {key} | {result['reference_mean']:.4f} | {result['challenger_mean']:.4f} | "
                         f"{result['paired_differences'][0]:+.4f} | {result['paired_differences'][1]:+.4f} |")
        lines.extend(["", comparison["limitation"] + "."])
    lines.extend(["", "Test evaluation remains disabled. See `experiments/archive/E008/history/e008-e015-study-controller/queue_status.json`",
                  "and `experiments/archive/E008/history/e008-e015-study-controller/queue.log` for execution state.", "", DOC_END])
    path = ROOT / "EXPERIMENTS.md"
    text = path.read_text(encoding="utf-8")
    if text.count(DOC_BEGIN) != 1 or text.count(DOC_END) != 1:
        raise ValueError("Missing/ambiguous managed experiment-record markers")
    before, remainder = text.split(DOC_BEGIN)
    _, after = remainder.split(DOC_END)
    temporary = path.with_suffix(".md.tmp")
    temporary.write_text(before + "\n".join(lines) + after, encoding="utf-8")
    os.replace(temporary, path)


def gat_memory_preflight(scope):
    import torch
    from torch_geometric.data import Batch
    training = scope["train"]
    worst = sorted(training, key=lambda e: (e["graph"].num_edges, e["graph"].num_nodes), reverse=True)[:16]
    batches = [training[:16], worst]
    device = scope["DEVICE"]
    cuda = str(device).startswith("cuda")
    reports = []
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if cuda else []):
        probe = scope["model_from_config"](scope["config"]).to(device)
        optimizer = torch.optim.Adam(probe.parameters(), lr=scope["LEARNING_RATE"])
        for examples in batches:
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            data = Batch.from_data_list([e["graph"] for e in examples]).to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = probe(data)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, data.y,
                                                                        pos_weight=scope["pos_weight"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            reports.append({"ids": [e["id"] for e in examples], "nodes": data.num_nodes,
                            "edges": data.num_edges, "loss": loss.item(),
                            "peak_allocated_bytes": torch.cuda.max_memory_allocated() if cuda else None})
        del optimizer, probe, logits, loss, data
    if cuda:
        torch.cuda.empty_cache()
    write(scope["OUTPUT"] / "memory_preflight.json", {"passed": True, "batches": reports})


def dev_analysis(scope):
    """One-time diagnostics using dev references; no test or training changes."""
    import torch
    target = STUDY / "dev_analysis"
    target.mkdir(exist_ok=True)
    validation = scope["validation"]
    for name, directory in (("E007", REFERENCE), ("E004", CONTROL)):
        checkpoint = torch.load(run_file(directory, "best.pt"), map_location="cpu", weights_only=True)
        model = scope["model_from_config"](checkpoint["config"]).to(scope["DEVICE"])
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        weight = torch.tensor(checkpoint["config"]["training"]["effective_pos_weight"], device=scope["DEVICE"])
        metrics, predictions = scope["evaluate"](model, validation, scope["DEVICE"], weight,
                                                **checkpoint["config"]["selection"])
        if any(abs(metrics[k] - checkpoint["dev_metrics"][k]) > 1e-7 for k in METRICS):
            raise ValueError(f"{name} frozen checkpoint no longer reproduces saved dev ROUGE")
        write(target / f"{name}_dev_metrics.json", metrics)
        scope["atomic_jsonl"](target / f"{name}_dev_predictions.jsonl", predictions)
        del model, checkpoint
    totals = {name: {k: 0.0 for k in METRICS} for name in ("lead2", "lead_trigram", "greedy_oracle2")}
    for example in validation:
        n = len(example["sentences"])
        choices = {"lead2": list(range(min(2, n))), "greedy_oracle2": example["gold"],
                   "lead_trigram": scope["select_sentences"](-torch.arange(n).float(), example["sentences"], 2, True)}
        for name, indices in choices.items():
            scores = scope["ROUGE"].score(example["reference"], " ".join(example["sentences"][i] for i in indices))
            for key, value in scores.items():
                totals[name][key + "_f1"] += value.fmeasure / len(validation)
    write(run_file(target, "reference_diagnostics.json"), {"documents": len(validation), "metrics": totals,
          "oracle_note": "Reference-aware greedy diagnostic, not a globally optimal upper bound"})


def stratify(scope):
    rows = [json.loads(line) for line in (scope["OUTPUT"] / "dev_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    buckets = {"1-10": [], "11-20": [], "21+": []}
    positions = {"0": 0, "1": 0, "2-4": 0, "5+": 0}
    reference_path = STUDY / "dev_analysis/E007_dev_predictions.jsonl"
    reference = ({r["id"]: r for r in (json.loads(line) for line in reference_path.read_text(encoding="utf-8").splitlines())}
                 if reference_path.exists() else {})
    for row in rows:
        n = row["sentence_count"]
        buckets["1-10" if n <= 10 else "11-20" if n <= 20 else "21+"].append(row)
        for i in row["selected_sentences"]:
            positions[str(i) if i < 2 else "2-4" if i < 5 else "5+"] += 1
    output = {"selected_position_counts": positions, "length_buckets": {}}
    for name, members in buckets.items():
        if members:
            means = {k: sum(row[k] for row in members) / len(members) for k in METRICS}
            item = {"documents": len(members), "metrics": means}
            if reference:
                item["delta_vs_E007_points"] = {k: 100 * (means[k] - sum(reference[row["id"]][k] for row in members) / len(members)) for k in METRICS}
            output["length_buckets"][name] = item
    write(scope["OUTPUT"] / "dev_diagnostics.json", output)


def worker(experiment, notebook):
    import torch
    scope = {"__name__": "__main__", "EXPERIMENT_ID_OVERRIDE": experiment}
    directory = None
    started = time.monotonic()
    try:
        with exclusive_lock(ROOT / "experiments/.gcn-training.lock"):
            for cell in read(notebook)["cells"]:
                if cell["cell_type"] != "code":
                    continue
                print("RUNNING CELL: " + cell["id"], flush=True)
                if directory is not None:
                    write(run_file(directory, "run_status.json"), {"status": "running", "phase": cell["id"], "updated_at": now()})
                if cell["id"] == "training":
                    if scope["RUN_TEST_EVALUATION"] or scope["config"] != scope["EXPECTED_CONFIG"]:
                        raise ValueError("Unsafe or unexpected resolved experiment configuration")
                    if experiment != "E008":
                        first = run_path("E008", scope)
                        for split in ("train", "dev"):
                            if read(run_file(directory, f"{split}_input_identity.json")) != read(run_file(first, f"{split}_input_identity.json")):
                                raise ValueError("Selected source/feature/adjacency contents changed between experiments")
                    if experiment == "E013":
                        gat_memory_preflight(scope)
                execute_cell(cell, scope, notebook)
                if cell["id"] == "configuration":
                    directory = scope["OUTPUT"]
                    write(run_file(directory, "experiment.json"), {"experiment": experiment, "parent": scope["PARENT_ID"],
                          "notebook_sha256": digest(notebook), "started_at": now(), "pid": os.getpid()})
            # A strict model reload and expected size check precede completion.
            checkpoint = torch.load(run_file(directory, "best.pt"), map_location="cpu", weights_only=True)
            reloaded = scope["model_from_config"](checkpoint["config"])
            reloaded.load_state_dict(checkpoint["state_dict"], strict=True)
            expected_parameters = PARAMETERS.get(experiment)
            if experiment == "E015":
                expected_parameters = read(STUDY / "challenger.json")["parameters"]
            parameters = sum(p.numel() for p in reloaded.parameters())
            if parameters != expected_parameters:
                raise ValueError(f"Unexpected parameter count: {parameters} != {expected_parameters}")
            if len(scope["history"]) != 10 or not all(torch.isfinite(p).all() for p in reloaded.parameters()):
                raise ValueError("Incomplete history or nonfinite checkpoint")
            if experiment == "E008":
                write(run_file(directory, "run_status.json"), {"status": "running", "phase": "dev_baseline_diagnostics", "updated_at": now()})
                dev_analysis(scope)
            stratify(scope)
            parent = read(scope["PARENT_RUN"] / "training_summary.json")
            reference = read(run_file(REFERENCE, "training_summary.json"))
            summary = {"status": "completed", "experiment": experiment, "parent": scope["PARENT_ID"],
                       "epochs": 10, "best_epoch": checkpoint["epoch"], "dev_metrics": checkpoint["dev_metrics"],
                       "parameters": parameters, "test_evaluated": False, "finished_at": now(),
                       "elapsed_seconds": time.monotonic() - started, "checkpoint": str(run_file(directory, "best.pt")),
                       "delta_vs_parent_points": {k: 100 * (checkpoint["dev_metrics"][k] - parent["dev_metrics"][k]) for k in METRICS},
                       "delta_vs_E007_points": {k: 100 * (checkpoint["dev_metrics"][k] - reference["dev_metrics"][k]) for k in METRICS}}
            write(run_file(directory, "training_summary.json"), summary)
            write(run_file(directory, "run_status.json"), {"status": "completed", "updated_at": now()})
            print(json.dumps(summary), flush=True)
            print(MARKER, flush=True)
    except BaseException as exc:
        if directory is not None:
            write(run_file(directory, "run_status.json"), {"status": "failed", "error": str(exc), "updated_at": now()})
            write(run_file(directory, "training_summary.json"), {"status": "failed", "experiment": experiment,
                  "error": f"{type(exc).__name__}: {exc}", "test_evaluated": False})
        traceback.print_exc()
        raise


def seed_comparison(scope):
    frozen = read(STUDY / "challenger.json")
    reference42 = read(run_file(REFERENCE, "training_summary.json"))["dev_metrics"]
    alternative42 = frozen["dev_metrics"]
    reference123 = read(run_file(run_path("E014", scope), "training_summary.json"))["dev_metrics"]
    alternative123 = read(run_file(run_path("E015", scope), "training_summary.json"))["dev_metrics"]
    comparison = {"reference": "E007", "challenger": frozen["experiment"], "seeds": [42, 123], "metrics": {}}
    for k in METRICS:
        r = [100 * reference42[k], 100 * reference123[k]]
        a = [100 * alternative42[k], 100 * alternative123[k]]
        comparison["metrics"][k] = {"reference_scores": r, "challenger_scores": a,
            "paired_differences": [a[i]-r[i] for i in range(2)],
            "reference_mean": sum(r)/2, "reference_range": [min(r), max(r)],
            "challenger_mean": sum(a)/2, "challenger_range": [min(a), max(a)]}
    comparison["positive_R1_at_both_seeds"] = all(v > 0 for v in comparison["metrics"]["rouge1_f1"]["paired_differences"])
    comparison["limitation"] = "Two seeds and repeatedly used dev data; not a statistical superiority claim"
    write(STUDY / "seed_comparison.json", comparison)


def execute_sequence(experiments, run_one):
    """Synchronous by construction: any exception prevents later launches."""
    for experiment in experiments:
        run_one(experiment)


def run_queue(resume=False):
    STUDY.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(STUDY / "queue.lock"):
        status_path = STUDY / "queue_status.json"
        if status_path.exists() and not resume:
            raise FileExistsError("Study already exists; inspect status before using --resume")
        if resume and not status_path.exists():
            raise FileNotFoundError("No study to resume")
        if not resume:
            if any((STUDY / name).exists() for name in ("train_gcn.source.ipynb", "runner.source.py", "source_hashes.json")):
                raise FileExistsError("Frozen study files already exist without a queue status; inspect the interrupted setup")
            shutil.copy2(NOTEBOOK, STUDY / "train_gcn.source.ipynb")
            shutil.copy2(__file__, STUDY / "runner.source.py")
            state = {"status": "running", "started_at": now(), "experiments": {}}
            write(STUDY / "source_hashes.json", {"notebook": digest(STUDY / "train_gcn.source.ipynb"),
                                                "runner": digest(STUDY / "runner.source.py")})
        else:
            state = read(status_path)
            hashes = read(STUDY / "source_hashes.json")
            if hashes != {"notebook": digest(STUDY / "train_gcn.source.ipynb"), "runner": digest(STUDY / "runner.source.py")}:
                raise ValueError("Frozen study source changed")
            if digest(__file__) != hashes["runner"]:
                raise ValueError("Resume with the study's frozen runner.source.py; current runner differs")
        notebook = STUDY / "train_gcn.source.ipynb"
        scope = notebook_scope(notebook)
        state.update(status="running", pid=os.getpid(), updated_at=now())
        state.pop("error", None)

        def save():
            state["updated_at"] = now()
            write(status_path, state)
            record_results(state)

        def launch(experiment):
            directory = run_path(experiment, scope)
            state["current_experiment"] = experiment
            if experiment == "E014":
                freeze_challenger(scope)
            if directory.exists():
                if not resume:
                    raise FileExistsError(f"Refusing to overwrite {directory}")
                summary = validate_completed(directory)
                state["experiments"][experiment] = {"status": "completed", "summary": summary, "run_dir": str(directory)}
                save()
                return
            directory.mkdir()
            shutil.copy2(notebook, run_file(directory, "train_gcn.source.ipynb"))
            state["experiments"][experiment] = {"status": "running", "run_dir": str(directory), "started_at": now()}
            save()
            print(f"START {experiment}: {directory}", flush=True)
            env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONUTF8="1")
            child = None
            try:
                with (run_file(directory, "training.log")).open("w", encoding="utf-8") as log:
                    child = subprocess.Popen([sys.executable, "-u", str(STUDY / "runner.source.py"),
                                              "--worker", experiment, "--notebook", str(run_file(directory, "train_gcn.source.ipynb"))],
                                             cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env)
                    state["experiments"][experiment]["pid"] = child.pid
                    save()
                    code = child.wait()  # Never start a second worker before this one exits.
                if code != 0:
                    tail = (run_file(directory, "training.log")).read_text(encoding="utf-8", errors="replace").splitlines()[-8:]
                    raise RuntimeError(f"{experiment} exited {code}: " + " | ".join(tail))
                project_layout.organize_run(directory)  # frozen worker writes flat files
                summary = validate_completed(directory)
            except BaseException:
                if child is not None and child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
                state["experiments"][experiment]["status"] = "failed"
                raise
            state["experiments"][experiment].update(status="completed", summary=summary, finished_at=now())
            save()
            print(f"COMPLETED {experiment}: dev R1={100*summary['dev_metrics']['rouge1_f1']:.4f}", flush=True)

        try:
            save()
            validate_completed(REFERENCE, new_run=False)
            validate_completed(CONTROL, new_run=False)
            execute_sequence(IDS, launch)
            seed_comparison(scope)
            state.update(status="completed", current_experiment=None, finished_at=now())
            save()
            print("E008–E015 QUEUE COMPLETED", flush=True)
        except BaseException as exc:
            state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            save()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Skip verified completed runs; refuse partial runs")
    parser.add_argument("--status", action="store_true", help="Read queue and active worker status without changing files")
    parser.add_argument("--worker", choices=IDS, help=argparse.SUPPRESS)
    parser.add_argument("--notebook", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if Path(sys.prefix).name.lower() != "generate_amr":
        raise RuntimeError("Use conda run --name generate_amr python ...")
    if args.status:
        state = read(STUDY / "queue_status.json") if (STUDY / "queue_status.json").exists() else {"status": "not_started"}
        current = state.get("current_experiment")
        if current and current in state.get("experiments", {}):
            path = run_file(Path(state["experiments"][current]["run_dir"]), "run_status.json")
            state["worker_status"] = read(path) if path.exists() else {"status": "starting"}
        print(json.dumps(state, indent=2))
    elif args.worker:
        if not args.notebook:
            parser.error("--worker requires --notebook")
        worker(args.worker, args.notebook)
    else:
        run_queue(resume=args.resume)


if __name__ == "__main__":
    main()
