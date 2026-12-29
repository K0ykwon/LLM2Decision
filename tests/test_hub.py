"""Hub compatibility tests. Never contact a hosted repo or use account credentials."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from llm2decision.hub import files, push, snapshot

HAS_HUB = importlib.util.find_spec("huggingface_hub") is not None


class HubTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.model = SimpleNamespace(
            path=self.root,
            depth=3,
            total_layers=7,
            selection="auto",
            num_parameters=180,
            _model=True,
        )
        (self.root / "export.json").write_text(
            json.dumps({"backend": "transformers", "key": "test"})
        )
        for name in (
            "readout.npz",
            "policy.json",
            "tokenizer/tokenizer_config.json",
            "backbone/config.json",
            "backbone/model.safetensors",
            "local.py",
            "tokenizer/key.env",
            "notes.txt",
            "backbone/.cache/example.json",
        ):
            file = self.root / name
            file.parent.mkdir(exist_ok=True, parents=True)
            file.write_bytes(b"{}")

    def test_upload_is_data_only(self):
        names = set(files(self.root))
        self.assertEqual(
            names,
            {
                "export.json",
                "readout.npz",
                "policy.json",
                "tokenizer/tokenizer_config.json",
                "backbone/config.json",
                "backbone/model.safetensors",
            },
        )
        (self.root / "readout.npz").unlink()
        with self.assertRaises(ValueError):
            files(self.root)

    def test_symlink_not_uploaded(self):
        (self.root / "tokenizer" / "vocab.json").symlink_to(self.root / "notes.txt")
        with self.assertRaises(ValueError):
            files(self.root)

    @unittest.skipUnless(HAS_HUB, "Install the conversion dependencies")
    def test_new_private_repository_and_model_card(self):
        with patch("huggingface_hub.HfApi") as client:
            api = client.return_value
            api.create_repo.return_value.repo_id = "example/decision"
            push(self.model, "example/decision")
            api.create_repo.assert_called_once_with(
                repo_id="example/decision",
                repo_type="model",
                private=True,
                exist_ok=False,
            )
            ops = api.create_commit.call_args.kwargs["operations"]
            self.assertEqual(
                {o.path_in_repo for o in ops}, set(files(self.root)) | {"README.md"}
            )
            self.assertIn(b"example/decision", ops[-1].path_or_fileobj)

    @unittest.skipUnless(HAS_HUB, "Install the conversion dependencies")
    def test_read_pinned_snapshot_offline(self):
        rev = "a" * 40
        path = self.root / "models--demo--example" / "snapshots" / rev
        path.mkdir(parents=True)
        self.assertEqual(
            snapshot(
                "demo/example", revision=rev, cache_dir=self.root, local_files_only=True
            ),
            path,
        )
