"""Offline public API tests with a locally constructed causal LM and tokenizer."""

import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from llm2decision import DecisionModel, convert

HAS_HF = all(
    importlib.util.find_spec(name) is not None
    for name in ("torch", "transformers", "tokenizers", "safetensors")
)


class ConversionAPI(unittest.TestCase):
    def test_selector_import_is_lightweight(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, llm2decision\n"
                    "heavy = {'torch', 'transformers', 'safetensors', 'tokenizers'}\n"
                    "assert heavy.isdisjoint(sys.modules), heavy.intersection(sys.modules)"
                ),
            ],
            check=True,
        )

    def test_fails_before_loading_for_invalid_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for kwargs in ({"depth": 0}, {"batch_size": -1}, {"jobs": True}):
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    convert(root, **kwargs)
            with self.assertRaises(TypeError):
                convert(object())
            with self.assertRaises(FileExistsError):
                convert(root, output_dir=root)
            with self.assertRaises(FileNotFoundError):
                DecisionModel.from_pretrained(root)


@unittest.skipUnless(HAS_HF, "Install the Hugging Face conversion dependencies")
class ConversionRoundTrip(unittest.TestCase):
    def setUp(self):
        import torch
        import transformers as hf
        from llm2decision._runtime.panel import DEMO
        from tokenizers import Tokenizer, models, pre_tokenizers

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        labels = {label.strip() for row in DEMO.values() for label in row[:2]}
        vocab = {word: i for i, word in enumerate(["[UNK]", *sorted(labels)])}
        tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        self.tokenizer = hf.PreTrainedTokenizerFast(
            tokenizer_object=tokenizer, unk_token="[UNK]"
        )
        cfg = hf.GPT2Config(
            vocab_size=len(vocab),
            bos_token_id=0,
            eos_token_id=0,
            n_positions=256,
            n_layer=2,
            n_head=2,
            n_embd=8,
            use_cache=False,
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(16)
            self.model = hf.AutoModelForCausalLM.from_config(cfg).train()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_one_block_export_and_offline_reload(self):
        import torch
        from transformers import AutoModel

        model = self.model
        source = {name: v.clone() for name, v in model.state_dict().items()}
        destination = self.root / "export"
        question = "고래는 포유류인가요?"
        with convert(model, self.tokenizer, depth=1) as decision:
            temporary = decision.path
            self.assertEqual((decision.depth, decision.total_layers), (1, 2))
            self.assertEqual(decision.selection, "manual")
            self.assertEqual(decision.policy["selected"], 1)
            expected = decision(question, lang="ko")
            self.assertIn(expected["answer"], ("네", "아니요"))
            decision.save_pretrained(destination)
        self.assertFalse(temporary.exists())
        with self.assertRaises(RuntimeError):
            decision(question, lang="ko")
        self.assertTrue(model.training)
        self.assertEqual(len(model.base_model.h), 2)
        torch.testing.assert_close(model.state_dict(), source, rtol=0, atol=0)

        base = AutoModel.from_pretrained(
            destination / "backbone", local_files_only=True
        )
        self.assertEqual(len(base.h), 1)
        self.assertIsNone(base.get_output_embeddings())
        with DecisionModel.from_pretrained(destination) as loaded:
            self.assertEqual(loaded.predict(question, lang="ko"), expected)
        self.assertTrue(destination.exists())

    def test_manual_cli_from_local_directory(self):
        from llm2decision.cli import main

        source = self.root / "source"
        self.model.save_pretrained(source, safe_serialization=True)
        self.tokenizer.save_pretrained(source)
        output = self.root / "decision"
        args = ["convert", str(source), "--depth", "1", "--out", str(output), "--json"]
        with redirect_stdout(io.StringIO()) as stream:
            self.assertEqual(main(args), 0)
        result = json.loads(stream.getvalue())
        self.assertEqual(result["selection"], "manual")
        self.assertEqual((result["depth"], result["total"]), (1, 2))
        with redirect_stdout(io.StringIO()) as stream:
            self.assertEqual(main(["predict", str(output), "A question?", "--json"]), 0)
        self.assertIn(json.loads(stream.getvalue())["answer"], ("Yes", "No"))

    def test_no_implicit_manual_fallback(self):
        output = self.root / "absent"
        with self.assertRaises(TypeError):
            convert(self.model, depth=1)
        with self.assertRaises(ValueError):
            convert(self.model, self.tokenizer, depth=2, output_dir=output)
        # Two blocks have no interior candidate for an automatic transition.
        with self.assertRaisesRegex(ValueError, "transition|three blocks"):
            convert(self.model, self.tokenizer, output_dir=output)
        self.assertFalse(output.exists())
        self.assertTrue(self.model.training)

    def test_last_position_matches_direct_autograd_on_frozen_lm(self):
        import numpy as np
        import torch

        from llm2decision.hf_calibration import _states

        model = self.model.eval()
        blocks = tuple(model.base_model.h)
        prompts = [([0, i, 2], (3, 4)) for i in range(8)]
        ids = torch.tensor([p[0] for p in prompts])
        outputs = []
        handles = [
            b.register_forward_hook(lambda _m, _a, result: outputs.append(result[0]))
            for b in blocks
        ]
        try:
            logits = model(input_ids=ids).logits
            grad = torch.autograd.grad(
                (logits[:, -1, 3] - logits[:, -1, 4]).sum(), outputs
            )
        finally:
            for handle in handles:
                handle.remove()
        model.requires_grad_(False).train()
        blocks[0].eval()
        with torch.no_grad():
            h, g = _states(model, blocks, prompts, batch_size=4)
        for i, (hidden, gradient) in enumerate(zip(outputs, grad, strict=True), 1):
            np.testing.assert_allclose(
                h[0, :, i], hidden[:, -1].detach().numpy(), atol=1e-6
            )
            np.testing.assert_allclose(g[0, :, i], gradient[:, -1].numpy(), atol=1e-6)
        self.assertTrue(model.training)
        self.assertFalse(blocks[0].training)
        self.assertTrue(
            all(p.grad is None and not p.requires_grad for p in model.parameters())
        )

    def test_native_choices_with_a_shared_prefix(self):
        from llm2decision.hf_calibration import tokens

        class Tokenizer:
            def encode(self, text, add_special_tokens):
                return [11, 12, 13, 14 if text.endswith("Yes") else 15, 16]

        self.assertEqual(
            tokens(Tokenizer(), "Question?", "en"), ([11, 12, 13], (14, 15))
        )
