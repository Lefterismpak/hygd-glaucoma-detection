"""Include the standalone quality-control suite in repository checks when Node is available."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[1] / "tools" / "split-qc"


class SplitQCTests(unittest.TestCase):
    def test_artifact_inventory(self):
        manifest = ROOT / "SHA256SUMS.txt"
        entries = {}
        for line in manifest.read_text(encoding="utf-8").splitlines():
            checksum, relative = line.split("  ", 1)
            self.assertNotIn(relative, entries)
            self.assertFalse(Path(relative).is_absolute())
            self.assertNotIn("..", Path(relative).parts)
            entries[relative] = checksum
        self.assertIn("HYGD-Split-QC.html", entries)
        self.assertIn("code/evidence.json", entries)
        for relative, expected in entries.items():
            source = ROOT / relative
            self.assertFalse(source.is_symlink())
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), expected, relative)

    def test_node_suite(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("Node.js is not installed")
        version = subprocess.check_output([node, "-p", "process.versions.node"], text=True).strip()
        if tuple(int(x) for x in version.split(".")[:2]) < (22, 15):
            self.skipTest("Run the standalone suite on Node.js 22.15 or later")
        tests = sorted((ROOT / "code" / "tests").glob("test-*.cjs"))
        self.assertTrue(tests)
        run = subprocess.run([node, "--test", *map(str, tests)], cwd=ROOT / "code",
                             text=True, capture_output=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
