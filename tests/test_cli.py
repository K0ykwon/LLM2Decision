import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "experiments" / "calibration"


def cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "llm2decision", *args],
        check=False,
        capture_output=True,
        text=True,
    )


class TestCLI(unittest.TestCase):
    def test_single_and_export(self):
        with tempfile.TemporaryDirectory() as work:
            src = DATA / "q30.npz"
            dest = Path(work) / "policies"
            proc = cli(src, "--out", dest, "--json")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            row = json.loads(proc.stdout)["q30"]
            self.assertEqual(row, json.loads((dest / "q30.json").read_text()))
            self.assertEqual(
                row["calibration_sha256"], hashlib.sha256(src.read_bytes()).hexdigest()
            )
            self.assertEqual(row["candidates"], [25, 26, 27, 28])
            self.assertEqual(row["min_risk_depths"], [25, 26, 27])
            self.assertEqual(row["selected"], 25)

    def test_directory(self):
        proc = cli(DATA)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(len(proc.stdout.splitlines()), 6)
        self.assertIn("q15: keep 20/28", proc.stdout)

    def test_empty_and_invalid_input(self):
        with tempfile.TemporaryDirectory() as work:
            self.assertEqual(cli(work).returncode, 2)
            path = Path(work) / "bad.npz"
            np.savez(path, labels=[1, 0])
            proc = cli(path)
            self.assertEqual(proc.returncode, 2)
            self.assertIn("Supply exactly", proc.stderr)

    def test_undetected(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "flat.npz"
            curve = np.zeros((2, 4))
            pairs = np.broadcast_to(np.eye(3), (4, 3, 3))
            np.savez(path, D=curve, g=curve, D_pairs=pairs, g_pairs=pairs)
            proc = cli(path, "--json")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIsNone(json.loads(proc.stdout)["flat"]["selected"])
