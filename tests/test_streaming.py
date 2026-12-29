"""Calibration parity on CPU and, when available, one or two CUDA devices."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

HAS_HF = all(
    importlib.util.find_spec(package) is not None
    for package in ("torch", "transformers", "safetensors")
)


@unittest.skipUnless(HAS_HF, "Install the conversion dependencies")
class StreamingTests(unittest.TestCase):
    def setUp(self):
        import torch
        import transformers as hf

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.torch = torch
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(828)
            self.model = hf.AutoModelForCausalLM.from_config(
                hf.OPTConfig(
                    vocab_size=32,
                    hidden_size=16,
                    num_hidden_layers=3,
                    num_attention_heads=4,
                    max_position_embeddings=256,
                    ffn_dim=32,
                    word_embed_proj_dim=12,
                    use_cache=False,
                )
            )
        self.blocks = tuple(self.model.base_model.decoder.layers)
        self.records = [([i + 2, 7, 2, 3], (8, 9)) for i in range(16)]

    def run_fit(self, device, stream, gradients=True):
        from llm2decision.hf_calibration import _states
        from llm2decision.streaming import collect

        return collect(
            _states,
            self.model,
            self.blocks,
            self.records,
            4,
            languages=8,
            with_gradients=gradients,
            device=device,
            stream=stream,
        )

    def compare(self, device):
        ref_h, ref_g = self.run_fit(device, False)
        staged_h, staged_g = self.run_fit(device, True)
        np.testing.assert_allclose(ref_h, staged_h, atol=1e-6)
        np.testing.assert_allclose(ref_g, staged_g, atol=1e-6)
        manual, grads = self.run_fit(device, True, gradients=False)
        self.assertIsNone(grads)
        np.testing.assert_allclose(manual[:, :, -1], ref_h[:, :, -1], atol=1e-6)

    def test_nested_stack_and_preserved_caller(self):
        from llm2decision.streaming import _replica

        self.blocks[0].eval()
        original = {k: v.clone() for k, v in self.model.state_dict().items()}
        self.compare("cpu")
        replica, staged = _replica(
            self.model, self.blocks, self.torch.device("cpu"), True
        )
        self.assertIs(replica.base_model.decoder.layers[0], staged[0])
        self.assertIsNot(self.blocks[0], staged[0].source)
        for p, q in zip(self.model.parameters(), replica.parameters(), strict=True):
            self.assertEqual(p.data_ptr(), q.data_ptr())
            self.assertTrue(p.requires_grad)
            self.assertFalse(q.requires_grad)
            self.assertIsNone(p.grad)
        self.assertTrue(self.model.training)
        self.assertFalse(self.blocks[0].training)
        self.torch.testing.assert_close(
            self.model.state_dict(), original, atol=0, rtol=0
        )

    def test_streaming_manual_export(self):
        from llm2decision._runtime.panel import DEMO
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast

        from llm2decision import DecisionModel, convert
        from llm2decision.hf import truncate

        labels = {label.strip() for row in DEMO.values() for label in row[:2]}
        vocab = {word: i for i, word in enumerate(["[UNK]", *sorted(labels)])}
        inner = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
        inner.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=inner, unk_token="[UNK]")
        prefix = truncate(self.model, "decoder.layers", 1, share_weights=True)
        original = self.blocks[0].fc1.weight
        copied = prefix.decoder.layers[0].fc1.weight
        self.assertIsNot(original, copied)
        self.assertEqual(original.data_ptr(), copied.data_ptr())
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "export"
            with convert(
                self.model,
                tokenizer,
                device="cpu",
                stream=True,
                depth=1,
                output_dir=output,
            ) as decision:
                expected = decision("Is a whale a mammal?")
            manifest = json.loads((output / "export.json").read_text())
            self.assertTrue(manifest["prompt"]["stream"])
            self.assertEqual(manifest["prompt"]["device"], "cpu")
            self.assertEqual(manifest["block_path"], "decoder.layers")
            with DecisionModel.from_pretrained(output) as restored:
                self.assertEqual((restored.depth, restored.total_layers), (1, 3))
                self.assertEqual(restored("Is a whale a mammal?"), expected)
        self.assertTrue(self.model.training)
        self.assertEqual(self.model.config.num_hidden_layers, 3)

    def test_calibration_cli_reports_cpu_measurements(self):
        import io
        import runpy
        from contextlib import redirect_stdout

        from llm2decision._runtime.panel import DEMO
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import PreTrainedTokenizerFast

        labels = {label.strip() for row in DEMO.values() for label in row[:2]}
        words = ["[UNK]", *sorted(labels), *map(str, range(12))]
        vocab = dict(zip(words, range(len(words)), strict=True))
        self.assertLessEqual(len(vocab), self.model.config.vocab_size)
        inner = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
        inner.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=inner, unk_token="[UNK]")
        script = (
            Path(__file__).resolve().parents[1]
            / "examples"
            / "benchmark_calibration.py"
        )
        with tempfile.TemporaryDirectory() as directory:
            self.model.save_pretrained(directory, safe_serialization=True)
            tokenizer.save_pretrained(directory)
            args = [str(script), directory, "--local-files-only", "--stream"]
            buf = io.StringIO()
            with patch("sys.argv", args), redirect_stdout(buf):
                runpy.run_path(str(script), run_name="__main__")
            output = json.loads(buf.getvalue())
        self.assertEqual(output["mode"], "stream")
        self.assertEqual(output["devices"], ["cpu"])
        self.assertEqual(output["examples"], 768)
        self.assertEqual(output["blocks"], 3)
        self.assertIn(output["status"], ("selected", "undetected"))
        self.assertEqual(output["gpu_peak_allocated_bytes"], {})
        self.assertGreater(output["calibration_seconds"], 0)

    def test_ordered_partitions(self):
        from llm2decision.streaming import _devices, _partitions

        cpu = self.torch.device("cpu")
        self.assertEqual(_partitions(24, 2, 8), [slice(0, 8), slice(8, 24)])
        with self.assertRaises(ValueError):
            _partitions(23, 2, 8)
        with self.assertRaises(ValueError):
            _devices("cpu,cpu", cpu)
        with (
            patch.object(self.torch.cuda, "is_available", return_value=False),
            self.assertRaisesRegex(RuntimeError, "unavailable"),
        ):
            _devices("cuda", cpu)
        expected = self.run_fit("cpu", False)
        # Exercise the worker split and join on every CI machine.
        with patch("llm2decision.streaming._devices", return_value=(cpu, cpu)):
            actual = self.run_fit("cpu", True)
        for ref, output in zip(expected, actual, strict=True):
            np.testing.assert_allclose(ref, output, atol=1e-6)

    def test_layer_major_replay(self):
        self.check_reference("cpu")

    def check_reference(self, device):
        import transformers as hf
        from llm2decision._runtime.engine import forward

        from llm2decision.hf_calibration import _states

        with self.torch.random.fork_rng(devices=[]):
            self.torch.manual_seed(29)
            lm = hf.AutoModelForCausalLM.from_config(
                hf.Qwen2Config(
                    vocab_size=32,
                    hidden_size=16,
                    num_hidden_layers=3,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    max_position_embeddings=128,
                    intermediate_size=32,
                    use_cache=False,
                    sliding_window=None,
                    rope_theta=10000.0,
                )
            )
        rows = [
            {
                "prefix": [1, i % 2 + 2],
                "suffix": [i + 4] * (i % 3 + 1),
                "choice": [12 + i, 21 + i],
            }
            for i in range(8)
        ]
        records = [(r["prefix"] + r["suffix"], r["choice"]) for r in rows]
        h, g = _states(lm, lm.base_model.layers, records, 4)
        with tempfile.TemporaryDirectory() as directory:
            lm.save_pretrained(directory, safe_serialization=True)
            output = Path(directory) / "states.npz"
            forward(
                "tiny",
                rows * 96,
                output,
                workers=1,
                cap=99,
                source_dir=directory,
                device=device,
            )
            with np.load(output, allow_pickle=False) as arrays:
                for name, expected in (("h", h), ("g", g)):
                    ref = np.repeat(expected[:, :, 1:], 96, axis=0)
                    np.testing.assert_allclose(
                        arrays[name][:, :, 1:], ref, atol=2e-5, rtol=2e-4
                    )

    def test_cuda(self):
        if not self.torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        self.compare("cuda:0")
        self.check_reference("cuda:0")

    def test_two_gpus(self):
        if self.torch.cuda.device_count() < 2:
            self.skipTest("Two CUDA devices required")
        for ref, output in zip(
            self.run_fit("cuda:0", False),
            self.run_fit("cuda:0,cuda:1", True),
            strict=True,
        ):
            np.testing.assert_allclose(ref, output, atol=2e-5, rtol=2e-4)
