"""Structural conversion of Hugging Face causal decoders with ordered blocks."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ._runtime.panel import DEMO, LANGS


def find_blocks(model, block_path=None):
    """Find an ordered block stack relative to the base model, independent of family."""
    from torch import nn

    base = model.base_model
    if block_path is not None:
        try:
            blocks = base.get_submodule(block_path)
        except AttributeError as exc:
            raise ValueError(f"No block stack at base_model.{block_path}") from exc
        if not isinstance(blocks, (nn.ModuleList, nn.Sequential)) or len(blocks) < 2:
            raise ValueError("Point block_path at an ordered transformer block stack.")
        return block_path, blocks
    # Exclude stacks nested in another stack (e.g. per-layer experts).
    stacks = {}
    for name, layer in base.named_modules():
        if (
            not name
            or not isinstance(layer, (nn.ModuleList, nn.Sequential))
            or len(layer) < 2
        ):
            continue
        if any(name.startswith(p + ".") for p in stacks):
            continue
        stacks[name] = layer
    expected = getattr(base.config, "num_hidden_layers", None)
    matches = {p: s for p, s in stacks.items() if len(s) == expected}
    if len(matches) == 1:
        return next(iter(matches.items()))
    if len(stacks) == 1:
        return next(iter(stacks.items()))
    options = ", ".join(stacks) or "none detected"
    raise ValueError(
        f"Specify block_path relative to model.base_model. Stacks: {options}"
    )


def truncate(model, path, depth, *, share_weights=False):
    """Return a separate prefix of the HF base, excluding the vocabulary projection."""
    from torch import nn

    base = model.base_model
    _, blocks = find_blocks(model, path)
    if type(depth) is not int or not 0 < depth < len(blocks):
        raise ValueError(f"depth must be between 1 and {len(blocks) - 1}")
    if (
        base is model
        and getattr(model, "get_output_embeddings", lambda: None)() is not None
    ):
        raise ValueError(
            "Cannot separate this model's vocabulary projection from its base."
        )
    # Copy only the prefix. In streaming mode the private module bindings
    # share read-only parameter storage with the CPU source during export.
    memo = {}
    if share_weights:
        for p in base.parameters():
            if p.device.type != "cpu":
                raise ValueError(
                    "For streaming, start with a CPU model or checkpoint path."
                )
            memo[id(p)] = nn.Parameter(p.detach(), requires_grad=False)
    kept = (
        nn.Sequential(*list(blocks)[:depth])
        if isinstance(blocks, nn.Sequential)
        else nn.ModuleList(list(blocks)[:depth])
    )
    memo[id(blocks)] = copy.deepcopy(kept, memo)
    prefix = copy.deepcopy(base, memo)
    cfg = prefix.config
    cfg.num_hidden_layers = depth
    for field in ("n_layer", "num_layers", "n_layers", "decoder_layers"):
        if getattr(cfg, field, None) == len(blocks):
            setattr(cfg, field, depth)
    for field in (
        "layer_types",
        "block_types",
        "layers_block_type",
        "attention_layers",
    ):
        if isinstance(getattr(cfg, field, None), (tuple, list)) and len(
            getattr(cfg, field)
        ) == len(blocks):
            setattr(cfg, field, getattr(cfg, field)[:depth])
    cfg._name_or_path = ""
    if hasattr(cfg, "use_cache"):
        cfg.use_cache = False
    cfg.architectures = [prefix.__class__.__name__]
    return prefix.eval()


def _last(model, block, ids):
    """Read the residual stream before any final model-wide normalization."""
    import torch

    state = []

    def collect(_module, _args, output):
        y = output[0] if isinstance(output, (tuple, list)) else output
        state.append(y[0, -1].detach().to(device="cpu", dtype=torch.float64).clone())

    handle = block.register_forward_hook(collect)
    try:
        with torch.inference_mode():
            device = model.get_input_embeddings().weight.device
            model(
                input_ids=torch.tensor([ids], device=device),
                use_cache=False,
                return_dict=True,
            )
    finally:
        handle.remove()
    if len(state) != 1:
        raise ValueError("Expected one final block invocation per question.")
    return state[0].numpy()


class HFDecision:
    """Offline inference on the exported base model and a single binary readout."""

    def __init__(self, path, info):
        from transformers import AutoModel, AutoTokenizer

        from .hf_calibration import tokens

        self.tokens = tokens
        self.info = info
        args = {"local_files_only": True, "trust_remote_code": False}
        self.tokenizer = AutoTokenizer.from_pretrained(path / "tokenizer", **args)
        self.base = AutoModel.from_pretrained(
            path / "backbone", use_safetensors=True, torch_dtype="auto", **args
        ).eval()
        # A one-block prefix is valid even though an input stack needs at least two.
        blocks = self.base.get_submodule(info["block_path"])
        if len(blocks) != info["depth"]:
            raise ValueError("Reconstructed stack has an unexpected depth.")
        self.block = blocks[-1]
        with np.load(path / "readout.npz", allow_pickle=False) as h:
            self.w, self.b = h["weight"], h["bias"]
        if (
            self.w.ndim != 1
            or self.b.shape != (len(LANGS),)
            or not (np.isfinite(self.w).all() and np.isfinite(self.b).all())
        ):
            raise ValueError("Invalid binary readout.")
        self.params = (
            sum(t.numel() for t in self.base.parameters()) + self.w.size + self.b.size
        )

    def predict(self, question, lang="en"):
        if lang not in LANGS or not question.strip():
            raise ValueError("Provide a nonempty question and a supported language.")
        ids, _ = self.tokens(self.tokenizer, question, lang)
        vec = _last(self.base, self.block, ids)
        score = float(vec @ self.w + self.b[LANGS.index(lang)])
        if not np.isfinite(score):
            raise ValueError("Nonfinite decision margin")
        return {
            "backbone": self.info["key"],
            "lang": lang,
            "depth": self.info["depth"],
            "total": self.info["full_blocks"],
            "parameters": self.params,
            "margin": score,
            "positive": score > 0,
            "answer": DEMO[lang][0 if score > 0 else 1].strip(),
        }


def build(
    model,
    tokenizer,
    destination,
    *,
    cache_dir,
    batch_size,
    block_path,
    depth,
    revision,
    device=None,
    stream=False,
):
    """Fit a fresh readout and save only a prefix, tokenizer and selected head."""
    import os

    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .hf_calibration import fit, tokens

    if isinstance(model, (str, os.PathLike)):
        if isinstance(model, os.PathLike) or str(model).startswith(("/", ".")):
            model = Path(model).expanduser().resolve(strict=True)
        options = {
            "cache_dir": cache_dir,
            "trust_remote_code": False,
            "revision": revision,
        }
        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(model, **options)
        model = AutoModelForCausalLM.from_pretrained(
            model, use_safetensors=True, torch_dtype="auto", **options
        )
    elif tokenizer is None:
        raise TypeError("Pass tokenizer=... when converting a loaded causal LM.")
    if not hasattr(model, "base_model") or not callable(
        getattr(tokenizer, "save_pretrained", None)
    ):
        raise TypeError("Expected a Transformers causal LM and its tokenizer.")
    if getattr(model.config, "is_encoder_decoder", False):
        raise ValueError(
            "This readout uses a single causal decoder and next-token logits."
        )
    path, blocks = find_blocks(model, block_path)
    if depth is not None and (type(depth) is not int or not 0 < depth < len(blocks)):
        raise ValueError(f"depth must be between 1 and {len(blocks) - 1}")
    if depth is None:
        policy, weights, biases, prompt = fit(
            model,
            tokenizer,
            blocks,
            batch_size=batch_size,
            device=device,
            stream=stream,
        )
        k = policy["selected"]
        if k is None:
            raise ValueError(
                "No supported transition. No export was created. "
                + policy.get("reason", "")
            )
        prefix = truncate(model, path, k, share_weights=stream)
        w, b = weights[k - 1], biases[k - 1]
    else:
        k = depth
        prefix = truncate(model, path, k, share_weights=stream)
        policy, weights, biases, prompt = fit(
            prefix,
            tokenizer,
            prefix.get_submodule(path),
            batch_size=batch_size,
            original_depth=len(blocks),
            device=device,
            stream=stream,
        )
        w, b = weights[0], biases[0]
    if prefix.get_input_embeddings().weight.device.type != "cpu":
        prefix.to("cpu")
    info = {
        "backend": "transformers",
        "key": model.config.model_type,
        "block_path": path,
        "depth": k,
        "full_blocks": len(blocks),
        "selection": "auto" if depth is None else "manual",
        "params": sum(t.numel() for t in prefix.parameters()) + w.size + b.size,
        "prompt": prompt,
    }
    del model, blocks
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "decision"
        stage.mkdir()
        prefix.save_pretrained(stage / "backbone", safe_serialization=True)
        tokenizer.save_pretrained(stage / "tokenizer")
        np.savez(stage / "readout.npz", weight=w, bias=b)
        for name, obj in [("export", info), ("policy", policy)]:
            (stage / (name + ".json")).write_text(
                json.dumps(obj, indent=2, allow_nan=False) + "\n"
            )
        # Check the actual checkpoint can be loaded with only the retained blocks.
        ids, _ = tokens(tokenizer, DEMO["en"][2], "en")
        original = _last(prefix, prefix.get_submodule(path)[-1], ids)
        del prefix
        restored = HFDecision(stage, info)
        ids2, _ = tokens(restored.tokenizer, DEMO["en"][2], "en")
        if ids != ids2 or info["params"] != restored.params:
            raise ValueError("Tokenizer or parameter count changed during export.")
        np.testing.assert_allclose(
            original, _last(restored.base, restored.block, ids2), rtol=1e-4, atol=1e-5
        )
        del restored
        stage.rename(destination)
