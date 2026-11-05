"""Verify the real cohort lock and rejection of changed membership/order/files."""
import importlib.util
import json
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("cohort_lock", ROOT / "scripts/liputan6/lock_training_dataset.py")
lock = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lock)


def rejected(callback, message):
    try:
        callback()
    except (ValueError, FileNotFoundError):
        return
    raise AssertionError(message)


def main():
    ids = lock.load_locked_train_ids(lock.DEFAULT_LOCK, lock.DEFAULT_MANIFEST)
    assert len(ids) == 116663
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp) / "lock"
        shutil.copytree(lock.DEFAULT_LOCK, folder)
        manifest = json.loads((folder / "split_manifest.json").read_text())
        candidate = Path(temp) / "candidate.json"
        manifest["train"].reverse()
        candidate.write_text(json.dumps(manifest))
        rejected(lambda: lock.load_locked_train_ids(folder, candidate), "Changed order accepted")
        manifest["train"][0] = manifest["dev"][0]
        candidate.write_text(json.dumps(manifest))
        rejected(lambda: lock.load_locked_train_ids(folder, candidate), "Split leakage accepted")
        # Updating the file checksum alone cannot change the locked training order.
        manifest = json.loads((folder / "split_manifest.json").read_text())
        manifest["train"].reverse()
        (folder / "split_manifest.json").write_text(json.dumps(manifest))
        receipt = json.loads((folder / "lock.json").read_text())
        receipt["files_sha256"]["split_manifest.json"] = lock.digest(folder / "split_manifest.json")
        (folder / "lock.json").write_text(json.dumps(receipt))
        rejected(lambda: lock.load_locked_train_ids(folder), "Reordered JSON accepted")
        with (folder / "split_manifest.json").open("ab") as stream:
            stream.write(b"changed")
        rejected(lambda: lock.load_locked_train_ids(folder), "Changed bytes accepted")
        (folder / "split_manifest.json").unlink()
        rejected(lambda: lock.load_locked_train_ids(folder), "Missing JSON accepted")
    print("PASS: exact 116,663 IDs, order, split isolation, changed JSON/receipt rejection, missing-file rejection")


if __name__ == "__main__":
    main()
