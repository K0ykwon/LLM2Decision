"""Offline architecture tests. Random initializations test block extraction only."""

import importlib.util
import tempfile
import unittest

HAS_HF = all(
    importlib.util.find_spec(package) is not None
    for package in ("torch", "transformers", "safetensors")
)


def _examples(hf):
    common = {
        "vocab_size": 64,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
        "use_cache": False,
    }
    decoder = dict(
        **common, hidden_size=32, num_attention_heads=4, max_position_embeddings=32
    )
    grouped = dict(**decoder, intermediate_size=64, num_key_value_heads=2)
    yield (
        hf.GPT2Config(
            **common, n_positions=32, n_layer=5, n_head=4, n_embd=32, n_inner=64
        ),
        "h",
        2,
    )
    yield hf.LlamaConfig(**grouped, num_hidden_layers=4), "layers", 3
    yield (
        hf.OPTConfig(
            **decoder, num_hidden_layers=6, ffn_dim=64, word_embed_proj_dim=24
        ),
        "decoder.layers",
        4,
    )
    yield (
        hf.GPTNeoXConfig(
            **decoder, num_hidden_layers=5, intermediate_size=64, rotary_pct=0.5
        ),
        "layers",
        3,
    )
    yield (
        hf.Qwen2Config(**grouped, num_hidden_layers=3, sliding_window=None),
        "layers",
        2,
    )
    yield (
        hf.Gemma2Config(
            **grouped,
            num_hidden_layers=4,
            head_dim=8,
            sliding_window=16,
            query_pre_attn_scalar=8,
        ),
        "layers",
        2,
    )


def _block_state(module, block, ids):
    """Read the raw block output, before the backbone's terminal norm or projection."""
    states = []

    def capture(_module, _args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        states.append(hidden.detach().clone())

    handle = block.register_forward_hook(capture)
    try:
        module(input_ids=ids, use_cache=False)
    finally:
        handle.remove()
    (state,) = states
    return state


@unittest.skipUnless(HAS_HF, "Install the Hugging Face conversion dependencies")
class TestHFTruncation(unittest.TestCase):
    def test_pre_norm_prefix_roundtrip(self):
        import torch
        import transformers as hf

        from llm2decision.hf import find_blocks, truncate

        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)
        ids = torch.tensor([[1, 16, 31, 10], [1, 5, 3, 13]])
        with torch.random.fork_rng(devices=[]):
            for config, expected_path, depth in _examples(hf):
                with self.subTest(model=config.model_type, depth=depth):
                    torch.manual_seed(417)
                    model = hf.AutoModelForCausalLM.from_config(config).eval()
                    base = model.base_model
                    path, layers = find_blocks(model)
                    self.assertEqual(path, expected_path)
                    self.assertIsInstance(layers, torch.nn.ModuleList)
                    self.assertIs(layers, base.get_submodule(path))
                    self.assertIs(find_blocks(model, block_path=path)[1], layers)
                    original_depth = config.num_hidden_layers
                    original_state = {
                        k: v.clone() for k, v in model.state_dict().items()
                    }
                    with torch.no_grad():
                        expected = _block_state(model, layers[depth - 1], ids)

                    prefix = truncate(model, path, depth).eval()
                    self.assertIsNot(prefix, base)
                    self.assertIsNot(prefix.config, base.config)
                    self.assertLess(prefix.num_parameters(), base.num_parameters())
                    with tempfile.TemporaryDirectory() as directory:
                        prefix.save_pretrained(directory, safe_serialization=True)
                        restored, info = hf.AutoModel.from_pretrained(
                            directory, local_files_only=True, output_loading_info=True
                        )
                    self.assertEqual(info["missing_keys"], [])
                    self.assertEqual(info["unexpected_keys"], [])

                    for candidate in (prefix, restored):
                        self.assertEqual(candidate.config.num_hidden_layers, depth)
                        kept = candidate.get_submodule(path)
                        self.assertEqual(len(kept), depth)
                        self.assertIsNone(candidate.get_output_embeddings())
                        with torch.no_grad():
                            actual = _block_state(candidate, kept[-1], ids)
                        torch.testing.assert_close(actual, expected)

                    self.assertEqual(model.config.num_hidden_layers, original_depth)
                    self.assertEqual(len(base.get_submodule(path)), original_depth)
                    self.assertIsNotNone(model.get_output_embeddings())
                    torch.testing.assert_close(
                        model.state_dict(), original_state, rtol=0, atol=0
                    )
