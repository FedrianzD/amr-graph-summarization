"""Synthetic checks for experiment models, selection, locking, and fail-stop queue."""

import copy
import importlib.util
import json
from pathlib import Path
import tempfile

import torch
from torch_geometric.data import Batch, Data

ROOT = Path(__file__).resolve().parents[2]


def load_runner():
    spec = importlib.util.spec_from_file_location("experiment_runner", ROOT / "scripts/liputan6/run_gcn_experiments.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def expect_failure(fn, kind=ValueError):
    try:
        fn()
    except kind:
        return
    raise AssertionError(f"Expected {kind.__name__}")


def main():
    torch.manual_seed(731)
    runner = load_runner()
    scope = runner.notebook_scope(ROOT / "notebooks/liputan6/local/train_gcn.ipynb",
                                  cells=("imports", "configuration", "model-evaluation"))
    scorer = scope["SentenceScorer"]
    edges = torch.tensor([[0, 1, 1, 2, 0, 2], [1, 0, 2, 1, 2, 0]])
    graph = Data(x=torch.randn(3, 768), edge_index=edges,
                 edge_weight=torch.tensor([.1, .1, .5, .5, .9, .9]))
    singleton = Data(x=torch.randn(1, 768), edge_index=torch.empty((2, 0), dtype=torch.long),
                     edge_weight=torch.empty(0))
    disconnected = Data(x=torch.randn(2, 768), edge_index=torch.empty((2, 0), dtype=torch.long),
                        edge_weight=torch.empty(0))
    counts = {"last": 492289, "concat": 525057, "layernorm": 526081,
              "context": 590593, "gatv2": 526593}
    for variant, count in counts.items():
        model = scorer(variant=variant).eval()
        assert sum(p.numel() for p in model.parameters()) == count
        batch = Batch.from_data_list([graph, singleton, disconnected])
        with torch.no_grad():
            torch.testing.assert_close(model(batch), torch.cat([model(g) for g in (graph, singleton, disconnected)]),
                                       rtol=1e-5, atol=1e-5)
        model(graph).sum().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        config = {"architecture": scope["ARCHITECTURES"][variant],
                  "model": {"input_dim": 768, "hidden": 256, "dropout": .3, "baseline": False}}
        restored = scope["model_from_config"](config).eval()
        restored.load_state_dict(model.state_dict(), strict=True)
        torch.testing.assert_close(restored(graph), model(graph))
        if variant == "context":
            # Graph membership must isolate predictions from unrelated documents.
            changed = singleton.clone()
            changed.x += 1000
            torch.testing.assert_close(model(Batch.from_data_list([graph, changed]))[:3], model(graph))
        if variant == "layernorm":
            first = model.norm1(model.conv1(graph.x, graph.edge_index, edge_weight=graph.edge_weight))
            torch.testing.assert_close(first.mean(dim=-1), torch.zeros(3), atol=1e-6, rtol=0)
        if variant == "gatv2":
            weighted = graph.clone()
            weighted.edge_weight.requires_grad_(True)
            model(weighted).sum().backward()
            assert torch.isfinite(weighted.edge_weight.grad).all()
            assert weighted.edge_weight.grad.abs().sum() > 0, "SMATCH attributes must enter attention"
        print(f"PASS: {variant} count, batching, singleton/disconnected graphs, gradients, reload")

    no_edges = scorer(baseline=True).eval()
    changed = graph.clone()
    changed.x[1:] += 1000
    torch.testing.assert_close(no_edges(graph)[0], no_edges(changed)[0])
    logits, labels = torch.tensor([.2, -.4]), torch.tensor([1., 0.])
    loss = torch.nn.functional.binary_cross_entropy_with_logits
    torch.testing.assert_close(loss(logits, labels, pos_weight=torch.tensor(1.)), loss(logits, labels))
    assert loss(logits, labels, pos_weight=torch.tensor(5.374528473268575)) > loss(logits, labels)

    # Frozen E004/E007 architecture compatibility without reading any dataset.
    for directory, variant in ((runner.CONTROL, "last"), (runner.REFERENCE, "concat")):
        source = directory / "train_gcn.source.ipynb"
        if source.exists():
            old = {}
            for cell in runner.read(source)["cells"]:
                if cell["cell_type"] == "code" and cell["id"] in {"imports", "model-evaluation"}:
                    runner.execute_cell(cell, old, source)
            reference = old["SentenceScorer"]().eval()
            upgraded = scorer(variant=variant).eval()
            upgraded.load_state_dict(reference.state_dict(), strict=True)
            torch.testing.assert_close(upgraded(graph), reference(graph), atol=0, rtol=0)
            print(f"PASS: {variant} architecture reproduces archived forward exactly")

    events = []
    def callback(experiment):
        events.append((experiment, "start"))
        if experiment == "E010":
            raise RuntimeError("intentional failure")
        events.append((experiment, "finish"))
    expect_failure(lambda: runner.execute_sequence(runner.IDS, callback), RuntimeError)
    assert events == [("E008", "start"), ("E008", "finish"), ("E009", "start"),
                      ("E009", "finish"), ("E010", "start")]
    candidates = [{"experiment": "E004", "parameters": 492289, "dev_metrics": {"rouge1_f1": .31}},
                  {"experiment": "E008", "parameters": 525057, "dev_metrics": {"rouge1_f1": .31}}]
    assert runner.choose_challenger(candidates)["experiment"] == "E004"
    candidates[1]["dev_metrics"]["rouge1_f1"] = .32
    assert runner.choose_challenger(candidates)["experiment"] == "E008"

    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary)
        with runner.exclusive_lock(path / "lock"):
            expect_failure(lambda: _lock_once(runner, path / "lock"), RuntimeError)
        _lock_once(runner, path / "lock")
        # Presets cannot accumulate edits from earlier experiments.
        parent = {"architecture": scope["ARCHITECTURES"]["concat"],
                  "model": {"input_dim": 768, "hidden": 256, "dropout": .3, "baseline": False},
                  "training": {"lr": .0003, "seed": 42, "requested_pos_weight": None,
                               "effective_pos_weight": 5.374528473268575}}
        runner.write(path / "config.json", parent)
        scope["REFERENCE_RUN"] = path
        positioned = scope["experiment_settings"]("E016")
        assert positioned["RAW_INPUT_DIM"] == 768
        assert positioned["POSITION_DIM"] == 16 and positioned["INPUT_DIM"] == 784
        assert positioned["EXPECTED_CONFIG"]["model"]["input_dim"] == 784
        assert positioned["EXPECTED_CONFIG"]["position_encoding"]["dim"] == 16
        assert positioned["EXPECTED_CONFIG"]["training"] == parent["training"]
        previous = None
        for experiment in runner.IDS[:7]:
            settings = scope["experiment_settings"](experiment)
            assert settings["BASELINE"] == (experiment == "E008")
            assert settings["POSITION_DIM"] == 0 and settings["INPUT_DIM"] == 768
            assert settings["LEARNING_RATE"] == (1e-4 if experiment == "E009" else 3e-4)
            assert settings["POS_WEIGHT"] == (1.0 if experiment == "E010" else None)
            assert settings["SEED"] == (123 if experiment == "E014" else 42)
            assert settings["RUN_TEST_EVALUATION"] is False
            previous = settings
        challenger = copy.deepcopy(parent)
        challenger["architecture"] = scope["ARCHITECTURES"]["last"]
        challenger["training"]["lr"] = .0001
        runner.write(path / "challenger/config.json", challenger)
        frozen = {"run_dir": str(path / "challenger"), "experiment": "E004", "config": challenger}
        final = scope["experiment_settings"]("E015", frozen)
        assert final["MODEL_VARIANT"] == "last" and final["LEARNING_RATE"] == .0001 and final["SEED"] == 123
        expected = copy.deepcopy(challenger)
        expected["training"]["seed"] = 123
        assert final["EXPECTED_CONFIG"] == expected
        changed = copy.deepcopy(challenger)
        changed["training"]["lr"] = .9
        runner.write(path / "challenger/config.json", changed)
        expect_failure(lambda: scope["experiment_settings"]("E015", frozen))

        # A directory/checkpoint alone must never count as a completed run.
        directory = path / "completed"
        directory.mkdir()
        runner.REFERENCE = directory
        manifest = {"train": ["1"], "dev": ["2"], "test": ["3"]}
        import hashlib
        config = {"architecture": scope["ARCHITECTURES"]["concat"],
                  "split_manifest_sha256": hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()}
        metrics = {"rouge1_f1": .32, "rouge2_f1": .15, "rougeL_f1": .25}
        summary = {"status": "completed", "best_epoch": 6, "dev_metrics": metrics, "test_evaluated": False}
        history = [dict(metrics, epoch=i, rouge1_f1=.32 if i == 6 else .30) for i in range(1, 11)]
        checkpoint = {"epoch": 6, "config": config, "architecture": config["architecture"],
                      "dev_metrics": metrics, "state_dict": {"weight": torch.ones(1)}}
        for name, value in {"config": config, "training_summary": summary, "history": history,
                            "split_manifest": manifest, "train_input_errors": [], "dev_input_errors": [],
                            "parent_comparison": {"passed": True}}.items():
            runner.write(directory / f"{name}.json", value)
        (directory / "training.log").write_text(runner.MARKER, encoding="utf-8")
        (directory / "train_gcn.source.ipynb").write_text("{}", encoding="utf-8")
        runner.write(directory / "experiment.json", {"notebook_sha256": runner.digest(directory / "train_gcn.source.ipynb")})
        prediction = dict(metrics, id="2", selected_sentences=[0, 1], sentence_count=2)
        (directory / "dev_predictions.jsonl").write_text(json.dumps(prediction) + "\n", encoding="utf-8")
        torch.save(checkpoint, directory / "best.pt")
        assert runner.validate_completed(directory)["best_epoch"] == 6
        (directory / "training.log").write_text("Still training", encoding="utf-8")
        expect_failure(lambda: runner.validate_completed(directory))
        (directory / "training.log").write_text(runner.MARKER, encoding="utf-8")
        runner.write(directory / "history.json", history[:-1])
        expect_failure(lambda: runner.validate_completed(directory))
        runner.write(directory / "history.json", history)
        prediction["selected_sentences"] = [0, 1, 2]
        (directory / "dev_predictions.jsonl").write_text(json.dumps(prediction) + "\n", encoding="utf-8")
        expect_failure(lambda: runner.validate_completed(directory))

    print("PASS: graph ablation, BCE weighting, fail-stop ordering, locks, challenger ties, isolated presets")


def _lock_once(runner, path):
    with runner.exclusive_lock(path):
        pass


if __name__ == "__main__":
    main()
