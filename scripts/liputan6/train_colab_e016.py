"""Train E016 from verified portable train/dev inputs; save best.pt only to Drive."""
import argparse
import hashlib
import json
import sys
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    bundle, output = args.bundle, args.output
    if (output / "config.json").exists() or (output / "best.pt").exists():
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
    scope = {"__name__": "__colab_e016__", "EXPERIMENT_ID_OVERRIDE": "SMOKE"}
    for cell in ("imports", "configuration", "data-helpers", "model-evaluation"):
        exec(compile(cells[cell], f"train_gcn.source.ipynb#{cell}", "exec"), scope)
    torch, np = scope["torch"], scope["np"]
    if not torch.cuda.is_available():
        raise RuntimeError("No GPU connected. Select a GPU runtime before starting full training.")
    assert scope["POSITION_DIM"] == 16 and scope["INPUT_DIM"] == 784
    manifest = json.loads((bundle / "split_manifest.json").read_text())
    parent = json.loads((bundle / "parent_config.json").read_text())
    assert hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest() == report["split_manifest_sha256"]
    assert parent["oracle"] == scope["ORACLE_SETTINGS"]
    assert not (set(manifest["train"]) & set(manifest["dev"]))
    assert not (set(manifest["test"]) & (set(manifest["train"]) | set(manifest["dev"])))
    scope.update(OUTPUT=output, EXPERIMENT_ID="E016", PARENT_ID="E007",
                 FROZEN_RUN=bundle, DEVICE="cuda", RUN_TEST_EVALUATION=False)
    # Same seed/setup as the maintained notebook, after model-free data preparation.
    scope["random"].seed(scope["SEED"])
    np.random.seed(scope["SEED"])
    torch.manual_seed(scope["SEED"])
    torch.cuda.manual_seed_all(scope["SEED"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    examples = {}
    for split in ("train", "dev"):
        rows = {}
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
                signature = hashlib.sha256(json.dumps(
                    {"sentences": sentences, "reference": row["reference"], "settings": parent["oracle"]},
                    ensure_ascii=False, sort_keys=True).encode()).hexdigest()
                assert signature == row["oracle_signature"]
                pe = scope["make_position_encoding"](n, 16)
                edges = a.nonzero(as_tuple=False).t().contiguous()
                y = torch.zeros(n, dtype=torch.float32)
                y[row["gold"]] = 1
                graph = scope["Data"](x=torch.cat([raw, pe], dim=-1), edge_index=edges,
                                      edge_weight=a[edges[0], edges[1]], y=y)
                rows[doc_id] = {"id": doc_id, "graph": graph, "sentences": sentences,
                                "reference": row["reference"], "gold": row["gold"]}
            del records
        assert set(rows) == set(manifest[split])
        examples[split] = [rows[doc_id] for doc_id in manifest[split]]
    train, validation = examples["train"], examples["dev"]
    positive = sum(int(e["graph"].y.sum()) for e in train)
    negative = sum(e["graph"].num_nodes for e in train) - positive
    assert (positive, negative) == (93579, 502943)
    config = json.loads(json.dumps(parent))
    config["model"]["input_dim"] = 784
    config["position_encoding"] = scope["position_encoding_config"]()
    config["packages"] = {name: scope["version"](name) for name in parent["packages"]}
    # Portable data replaces local paths, without changing cohort/label/model settings.
    config["features"] = {s: [str(bundle / p["name"]) for p in report["parts"] if p["split"] == s]
                          for s in ("train", "dev")}
    config["source_root"] = "canonical text packed in verified bundle"
    config["adjacency_root"] = "SMATCH matrices packed in verified bundle"
    config["train_amr_db"] = "exact indices checked locally before packaging"
    config["factuality_csv"] = "SHA-256 verified locally before packaging"
    config["execution"] = {"experiment": "E016", "platform": "Colab", "test_evaluated": False,
                           "checkpoint_policy": "best.pt only",
                           "bundle_manifest_sha256": digest(bundle / "bundle_manifest.json")}
    scope.update(train=train, validation=validation, config=config,
                 pos_weight=torch.tensor(negative / positive, dtype=torch.float32, device="cuda"))
    for name, value in (("config.json", config), ("split_manifest.json", manifest),
                        ("bundle_manifest.json", report)):
        scope["atomic_json"](output / name, value)
    (output / "train_gcn.source.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    (output / "train_colab_e016.py").write_text(Path(__file__).read_text(encoding="utf-8"), encoding="utf-8")
    training = cells["training"]
    last_save = '    atomic_checkpoint(OUTPUT / "last.pt", checkpoint)\n'
    assert training.count(last_save) == 1
    training = training.replace(last_save, "")
    (output / "executed_training.py").write_text(training, encoding="utf-8")
    print(f"Ready: train={len(train)}, dev={len(validation)}, GPU={torch.cuda.get_device_name()}; best.pt only", flush=True)
    exec(compile(training, "executed_training.py", "exec"), scope)
    best = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    scope["atomic_json"](output / "training_summary.json", {
        "status": "completed", "experiment": "E016", "parent": "E007",
        "epochs": len(scope["history"]), "best_epoch": best["epoch"],
        "dev_metrics": best["dev_metrics"], "parameters": scope["parameter_count"],
        "test_evaluated": False, "checkpoint_policy": "best.pt only"})
    assert not (output / "last.pt").exists()
    print("E016 COLAB TRAINING COMPLETED; results saved to Drive", flush=True)


if __name__ == "__main__":
    main()
