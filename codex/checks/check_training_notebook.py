"""Execute the self-contained training notebook on synthetic train/dev/test inputs."""

import json
import tempfile
import sqlite3
from contextlib import closing
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Batch


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks/liputan6/local/train_gcn.ipynb"


def main():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(notebook)
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        source = root / "source"
        adjacency = root / "adjacency"
        feature_paths = {}
        ids = {"train": ["1", "2", "3", "4"], "dev": ["5", "6"], "test": ["7", "8"]}
        article = [["alpha", "beta", "gamma"], ["alpha", "beta", "gamma", "duplicate"],
                   ["delta", "epsilon", "zeta"], ["irrelevant", "news"]]
        for split, members in ids.items():
            (source / split).mkdir(parents=True)
            (adjacency / split).mkdir(parents=True)
            records = []
            for doc_id in members:
                content = {"clean_article": article, "clean_summary": [article[0], article[2]],
                           "extractive_summary": [3]}  # Deliberately disagrees with greedy oracle.
                (source / split / f"{doc_id}.json").write_text(json.dumps(content), encoding="utf-8")
                a = np.full((4, 4), 0.5, dtype=np.float32)
                np.fill_diagonal(a, 0)
                np.save(adjacency / split / f"{doc_id}.npy", a)
                records.append({"id": doc_id, "embeddings": torch.randn(4, 768)})
            feature_paths[split] = root / f"{split}.pt"
            torch.save(records, feature_paths[split])
        # Highest-scoring docs are incomplete or have equal-count misaligned indices.
        amr_db = root / "train.sqlite"
        with closing(sqlite3.connect(amr_db)) as db, db:
            db.executescript("""
                CREATE TABLE storage_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                INSERT INTO storage_metadata VALUES ('schema_version', 'amr-documents-v1');
                CREATE TABLE graphs (
                    split TEXT, doc_id TEXT, sent_idx INTEGER, sentence_id TEXT, amr_penman TEXT,
                    PRIMARY KEY(split, doc_id, sent_idx), UNIQUE(split, sentence_id));
            """)
            for doc_id, indices in {"1": [0, 1, 2], "2": range(4),
                                    "3": range(4), "4": [0, 1, 2, 4]}.items():
                db.executemany("INSERT INTO graphs VALUES (?, ?, ?, ?, ?)",
                               [("train", doc_id, i, f"{doc_id}_{i}", "(a / alpha)")
                                for i in indices])
        train_records = torch.load(feature_paths["train"], weights_only=True)
        shards = [root / "train_1.pt", root / "train_2.pt"]
        torch.save(train_records[:2], shards[0])
        torch.save(train_records[2:], shards[1])
        feature_paths["train"] = shards
        np.savez_compressed(adjacency / "train.npz", **{
            doc_id: np.load(adjacency / "train" / f"{doc_id}.npy") for doc_id in ids["train"]})
        scores = root / "scores.csv"
        pd.DataFrame({"id": list("12345678"),
                      "split": ["train"] * 4 + ["validation"] * 2 + ["test"] * 2,
                      "factuality": [1] * 8,
                      "prob_yes_factuality": [0.95, 0.9, 0.9, 0.94, 1.0, 1.0, 1.0, 1.0]}).to_csv(scores, index=False)
        scope = {"__name__": "__notebook_smoke__", "EXPERIMENT_ID_OVERRIDE": "SMOKE"}
        for index, cell in enumerate(notebook.cells):
            if cell.cell_type != "code":
                continue
            exec(compile(cell.source, f"{NOTEBOOK}:cell-{index}", "exec"), scope)
            if cell.id == "configuration":
                scope.update({"ROOT": root, "FEATURE_PATHS": feature_paths,
                              "SOURCE_ROOT": source, "ADJACENCY_ROOT": adjacency,
                              "FACTUALITY_CSV": scores, "TRAIN_DOCUMENTS": 2, "TRAIN_AMR_DB": amr_db,
                              "OUTPUT": root / "run", "EPOCHS": 1, "BATCH_SIZE": 2,
                              "DROPOUT": 0.0, "DEVICE": "cpu", "RUN_TEST_EVALUATION": True})
        assert scope["train_ids"] == ["2", "3"], "Rank continuous scores, exclude dev/test, break ties by ID"
        exclusions = pd.read_csv(scope["OUTPUT"] / "train_amr_excluded.csv", dtype={"id": str})
        assert exclusions["id"].tolist() == ["1", "4"]
        assert set(exclusions["reason"]) == {"incomplete_or_misaligned_amr"}
        assert scope["manifest"]["factuality_rank"].tolist() == [3, 4]
        assert len(scope["train"]) == 2 and len(scope["validation"]) == 2
        assert scope["train"][0]["gold"] == [0, 2], "Must regenerate oracle, not reuse extractive_summary"
        assert scope["history"][-1]["epoch"] == 1
        assert scope["test_metrics"]["documents"] == 2
        assert scope["best_rouge"] == scope["history"][-1]["rouge1_f1"]
        selected = scope["select_sentences"](torch.tensor([3., 2., 1., 0.]),
                                              [" ".join(s) for s in article], 2, True)
        assert selected == [0, 2], "Must block the repeated trigram"
        chosen = scope["select_sentences"](torch.tensor([-1., -2., -3., -4.]),
                                            [" ".join(s) for s in article], 2, True)
        assert len(chosen) == 2, "Ranked top-K is not positive-only selection"
        assert scope["ORACLE_SETTINGS"]["max_sentences"] == 2
        assert scope["greedy_oracle"](["alpha", "beta", "gamma"], "alpha beta gamma") == [0, 1]
        scope["ORACLE_SETTINGS"]["max_sentences"] = None
        assert scope["cached_oracle"]("train", "budget", ["alpha", "beta", "gamma"],
                                         "alpha beta gamma") == [0, 1, 2]
        scope["ORACLE_SETTINGS"]["max_sentences"] = 2
        assert scope["cached_oracle"]("train", "budget", ["alpha", "beta", "gamma"],
                                         "alpha beta gamma") == [0, 1], "Cap must invalidate unlimited caches"
        assert scope["greedy_oracle"](["alpha", "alpha"], "alpha") == [0]
        assert scope["cached_oracle"]("train", "2", ["alpha", "beta"], "beta") == [1]
        model = scope["model"].eval()
        assert scope["config"]["architecture"] == "residual-gcn-concat-mlp-v3"
        assert model.head[0].in_features == 512
        assert scope["INPUT_DIM"] == 784 and scope["RAW_INPUT_DIM"] == 768
        assert scope["config"]["position_encoding"] == {
            "method": "sinusoidal", "dim": 16, "raw_input_dim": 768,
            "base": 10000.0, "start_index": 0, "scope": "per-document",
        }
        assert sum(p.numel() for p in model.parameters()) == 533249
        graphs = [example["graph"] for example in scope["train"]]
        pe = scope["make_position_encoding"](4, 16)
        torch.testing.assert_close(pe[0, 0::2], torch.zeros(8))
        torch.testing.assert_close(pe[0, 1::2], torch.ones(8))
        torch.testing.assert_close(pe[1, :2], torch.tensor([np.sin(1), np.cos(1)], dtype=torch.float32))
        torch.testing.assert_close(pe[1, -2:], torch.tensor(
            [np.sin(10 ** -3.5), np.cos(10 ** -3.5)], dtype=torch.float32))
        for graph, doc_id in zip(graphs, scope["train_ids"]):
            assert graph.x.shape == (4, 784)
            torch.testing.assert_close(graph.x[:, 768:], pe)
            raw = next(row["embeddings"] for row in train_records if row["id"] == doc_id)
            torch.testing.assert_close(graph.x[:, :768], raw)
        assert scope["make_position_encoding"](1, 16).shape == (1, 16)
        assert scope["make_position_encoding"](4, 0).shape == (4, 0)
        # Lina's canonical preprocessing preserves sentence boundaries and token spacing.
        sentences, reference = scope["source_texts"]({"clean_article": article,
                                                     "clean_summary": [article[0], article[2]]})
        assert sentences == [" ".join(words) for words in article]
        assert reference == " ".join([sentences[0], sentences[2]])
        # F1, no stemming, and macro document averaging are the upstream evaluation protocol.
        scores = scope["ROUGE"].score("alpha beta gamma", "alpha beta")
        assert abs(scores["rouge1"].fmeasure - .8) < 1e-12
        assert scope["ROUGE"].score("cats", "cat")["rouge1"].fmeasure == 0
        with torch.no_grad():
            torch.testing.assert_close(model(Batch.from_data_list(graphs)),
                                       torch.cat([model(graph) for graph in graphs]), atol=1e-5, rtol=1e-5)
            graph = graphs[0]
            h1 = torch.relu(model.conv1(graph.x, graph.edge_index, edge_weight=graph.edge_weight))
            h2 = model.conv2(h1, graph.edge_index, edge_weight=graph.edge_weight) + model.skip(graph.x)
            torch.testing.assert_close(model(graph), model.head(torch.cat([h1, h2], dim=-1)).squeeze(-1))
        model.zero_grad()
        model(graphs[0]).sum().backward()
        for layer in (model.conv1, model.conv2, model.skip, model.head):
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in layer.parameters())
        broken = root / "missing.pt"
        torch.save([{"id": "2", "embeddings": torch.zeros(4, 768)}], broken)
        try:
            scope["load_feature_map"](broken, ["2", "3"])
        except ValueError as exc:
            assert "missing" in str(exc)
        else:
            raise AssertionError("Missing ranked features must fail, not silently replace documents")
        predictions = scope["OUTPUT"] / "test_predictions.jsonl"
        assert len(predictions.read_text(encoding="utf-8").splitlines()) == 2
        assert (scope["OUTPUT"] / "best.pt").is_file()
        assert (scope["OUTPUT"] / "last.pt").is_file()
        assert not list(scope["OUTPUT"].rglob("*.tmp"))
        # Final evaluation must also work without preparing/training again.
        standalone = {"__name__": "__evaluation_only__", "EXPERIMENT_ID_OVERRIDE": "SMOKE"}
        for cell in notebook.cells:
            if cell.cell_type != "code" or cell.id not in {
                "imports", "configuration", "data-helpers", "model-evaluation", "final-test"
            }:
                continue
            exec(compile(cell.source, f"{NOTEBOOK}:{cell.id}", "exec"), standalone)
            if cell.id == "configuration":
                standalone.update({"FEATURE_PATHS": feature_paths, "SOURCE_ROOT": source,
                                   "ADJACENCY_ROOT": adjacency, "OUTPUT": scope["OUTPUT"],
                                   "DEVICE": "cpu", "RUN_TEST_EVALUATION": True})
        assert "train" not in standalone and standalone["test_metrics"]["documents"] == 2
        # Frozen selection reuses exact IDs, and must fail if coverage changes.
        original_output = scope["OUTPUT"]
        scope.update(FROZEN_RUN=original_output, OUTPUT=root / "frozen-run")
        frozen_manifest = scope["select_train_manifest"]()
        assert frozen_manifest["id"].tolist() == ["2", "3"]
        assert scope["cached_oracle"]("train", "3", [" ".join(s) for s in article],
                                         " ".join(article[0] + article[2])) == [0, 2]
        assert not (scope["OUTPUT"] / "oracle_cache/train/3.json").exists(), "Reuse valid parent cache read-only"
        with closing(sqlite3.connect(amr_db)) as db, db:
            db.execute("DELETE FROM graphs WHERE doc_id='2' AND sent_idx=0")
        try:
            scope["select_train_manifest"]()
        except ValueError as exc:
            assert "completeness" in str(exc)
        else:
            raise AssertionError("Frozen IDs must fail if AMR coverage changes")
    print("PASS: ranking/splits, greedy labels/cache, residual minibatch GCN, trigram selection, "
          "ROUGE checkpoint selection, held-out test, missing-input failure, atomic outputs")


if __name__ == "__main__":
    main()
