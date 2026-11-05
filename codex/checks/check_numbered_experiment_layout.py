"""Exercise the Windows relocation tool on disposable fixture directories."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "codex/maintenance/organize_experiment_folders.ps1"


class NumberedLayoutChecks(unittest.TestCase):
    def invoke(self, root, mappings, apply=False):
        plan = root / "plan.json"
        plan.write_text(json.dumps({"moves": mappings}), encoding="utf-8")
        command = [shutil.which("pwsh") or "powershell", "-NoProfile", "-File", str(SCRIPT),
                   "-Root", str(root), "-PlanPath", str(plan)]
        if apply:
            command.append("-Apply")
        return subprocess.run(command, capture_output=True, text=True)

    def fixture(self, root):
        source = root / "runs/old-e024"
        source.mkdir(parents=True)
        (source / "best.pt").write_bytes(b"checkpoint fixture")
        (source / "config.json").write_text('{"seed":42}', encoding="utf-8")
        return [{"from": "runs/old-e024", "to": "runs/E024/smatch-s42", "kind": "experiment"}]

    def test_dry_run_does_not_move_data(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            result = self.invoke(root, self.fixture(root))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((root / "runs/old-e024/best.pt").is_file())
            self.assertFalse((root / "runs/E024").exists())

    def test_apply_retains_both_paths_and_hidden_alias_only(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            result = self.invoke(root, self.fixture(root), apply=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            for name in ("runs/old-e024", "runs/E024/smatch-s42"):
                self.assertEqual((root / name / "best.pt").read_bytes(), b"checkpoint fixture")
            import stat
            self.assertTrue((root / "runs/old-e024").lstat().st_file_attributes & stat.FILE_ATTRIBUTE_HIDDEN)
            self.assertFalse((root / "runs/E024/smatch-s42").stat().st_file_attributes & stat.FILE_ATTRIBUTE_HIDDEN)
            receipt = json.loads((root / "plan.receipt.json").read_text(encoding="utf-8-sig"))
            self.assertEqual(receipt["state"], "complete")
            self.assertEqual(receipt["moves"][0]["verified_files"], 2)

    def test_collision_and_escape_stop_before_any_move(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            mappings = self.fixture(root)
            (root / "runs/E024/smatch-s42").mkdir(parents=True)
            self.assertNotEqual(self.invoke(root, mappings, apply=True).returncode, 0)
            self.assertTrue((root / "runs/old-e024/best.pt").is_file())
            mappings[0]["to"] = "../outside"
            self.assertNotEqual(self.invoke(root, mappings, apply=True).returncode, 0)
            self.assertTrue((root / "runs/old-e024/best.pt").is_file())


if __name__ == "__main__":
    unittest.main()
