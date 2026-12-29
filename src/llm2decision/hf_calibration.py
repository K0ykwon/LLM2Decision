"""Calibrate a causal LM using its own decoder blocks, tokenizer and logits."""

import inspect
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ._runtime import geometry
from ._runtime.calibrate import fit_items
from ._runtime.panel import DEMO, LANGS
from .selector import select_depth


def tokens(tokenizer, question, lang):
    """Encode the shared prompt and first distinct native answer token IDs.

    Tokenize both complete continuations in context. Some tokenizers merge
    punctuation into an answer or start two answers with the same byte.
    Keep all shared tokens as context for both calibration and prediction.
    """
    if lang not in DEMO or not isinstance(question, str) or not question.strip():
        raise ValueError("Provide a nonempty question and supported language")
    fmt = DEMO[lang]
    context = "".join(
        f"Q: {q}\nA:{fmt[i]}\n" for q, i in zip(fmt[2:], (0, 1, 1, 0), strict=True)
    )
    context += f"Q: {question}\nA:"

    def encode(text):
        result = tokenizer.encode(text, add_special_tokens=True)
        return list(map(int, getattr(result, "ids", result)))

    positive, negative = (encode(context + answer) for answer in fmt[:2])
    for i, (a, b) in enumerate(zip(positive, negative, strict=False)):
        if a != b and i:
            return positive[:i], (a, b)
    raise ValueError(
        f"Tokenizer cannot distinguish the two native answers for {lang} in context"
    )


def _forward_args(model):
    params = inspect.signature(model.forward).parameters
    options = {}
    if "use_cache" in params:
        options["use_cache"] = False
    for key in ("logits_to_keep", "num_logits_to_keep"):
        if key in params:
            options[key] = 1
            break
    return options


def _states(model, blocks, records, batch_size, *, with_gradients=True):
    """Collect the last position of each pre-normalization block output."""
    import torch

    device = model.get_input_embeddings().weight.device
    kwargs = _forward_args(model)
    groups = defaultdict(list)
    for row, (prompt, _) in enumerate(records):
        groups[len(prompt)].append(row)
    states = {}
    hidden = None

    def hook(module, inputs, output):
        state = output if torch.is_tensor(output) else output[0]
        if not torch.is_tensor(state) or state.ndim != 3:
            raise ValueError("Expected [batch, sequence, width] block outputs")
        if module in states:
            raise ValueError(
                "Shared/recurrent decoder blocks require a separate adapter"
            )
        # For frozen models enable differentiation starting at the first
        # block output. Parameter flags and accumulated gradients stay intact.
        if with_gradients and not state.requires_grad:
            state.requires_grad_(True)
        states[module] = state

    mode = [(module, module.training) for module in model.modules()]
    try:
        with (
            ExitStack() as stack,
            torch.inference_mode(not with_gradients),
            torch.set_grad_enabled(with_gradients),
        ):
            model.eval()
            for block in blocks:
                stack.callback(block.register_forward_hook(hook).remove)
            for length, rows in groups.items():
                for offset in range(0, len(rows), batch_size):
                    indices = rows[offset : offset + batch_size]
                    ids = torch.tensor([records[i][0] for i in indices], device=device)
                    states.clear()
                    output = model(input_ids=ids, **kwargs)
                    if len(states) != len(blocks):
                        raise ValueError(
                            "Expected every decoder block to run exactly once"
                        )
                    layers = [states[block] for block in blocks]
                    expected = (len(indices), length, layers[0].shape[-1])
                    if any(t.shape != expected for t in layers):
                        raise ValueError(
                            "Expected uniform batch-first decoder block outputs"
                        )
                    if hidden is None:
                        # Reserve column 0 for the excluded embedding slot in the
                        # shared calibration format. Only blocks 1..L are scored.
                        shape = (len(records), len(blocks) + 1, layers[0].shape[-1])
                        hidden = np.zeros(shape, dtype=np.float32)
                        grads = np.zeros_like(hidden) if with_gradients else None
                    hidden[indices, 1:] = _last_positions(layers)
                    if with_gradients:
                        answers = torch.tensor(
                            [records[i][1] for i in indices], device=device
                        )
                        logits = (
                            output.logits if hasattr(output, "logits") else output[0]
                        )
                        pair = logits[:, -1].gather(1, answers).float()
                        margin = (pair[:, 0] - pair[:, 1]).sum()
                        gradients = torch.autograd.grad(margin, layers)
                        grads[indices, 1:] = _last_positions(gradients)
                        del logits, pair, margin, gradients
                    states.clear()
                    del output, layers
    finally:
        states.clear()
        for module, training in mode:
            module.training = training
    shape = (-1, len(LANGS), *hidden.shape[1:])
    return hidden.reshape(shape), grads.reshape(shape) if grads is not None else None


def _last_positions(tensors):
    import torch

    final = torch.stack([x[:, -1].detach() for x in tensors], dim=1)
    return final.float().cpu().numpy()


def _readouts(hidden, items):
    """Compute the same topic-balanced shared direction for any layer width."""
    topics = [item["topic"] for item in items]
    names, ids, counts = np.unique(topics, return_inverse=True, return_counts=True)
    p = 1.0 / (len(names) * counts[ids])
    signed = 2 * p * (2 * np.asarray([item["y"] for item in items], dtype=float) - 1)
    n, nlang, depth, width = hidden.shape
    weights = np.empty((depth - 1, width), dtype=np.float64)
    biases = np.empty((depth - 1, nlang), dtype=np.float64)
    for layer in range(1, depth):
        x = hidden[:, :, layer, :].astype(np.float64).reshape(n, -1)
        center = (p @ x).reshape(nlang, width)
        weights[layer - 1] = (signed @ x).reshape(nlang, width).mean(axis=0)
        biases[layer - 1] = -center @ weights[layer - 1]
    return weights, biases


def fit(
    model,
    tokenizer,
    blocks,
    *,
    batch_size=8,
    original_depth=None,
    device=None,
    stream=False,
):
    """Calibrate all blocks, or only the last block of an explicit prefix.

    For manual conversion, model is already truncated and original_depth
    records how many blocks were present before truncation.
    """
    from .streaming import collect

    blocks = tuple(blocks)
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if not blocks or len(set(blocks)) != len(blocks):
        raise ValueError("Expected distinct decoder blocks")
    items = fit_items()
    records = [
        tokens(tokenizer, item["q"][lang], lang) for item in items for lang in LANGS
    ]
    manual = original_depth is not None
    hidden, grads = collect(
        _states,
        model,
        blocks,
        records,
        batch_size,
        languages=len(LANGS),
        with_gradients=not manual,
        device=device,
        stream=stream,
    )
    weights, biases = _readouts(hidden, items)
    if manual:
        policy = {
            "status": "manual",
            "selected": len(blocks),
            "blocks": original_depth,
            "candidates": [],
            "profile": [],
        }
    elif len(blocks) < 3:
        # The sign rule has no interior candidate. A manual cut can still use
        # a fitted readout (e.g. retaining the first of two blocks).
        policy = {
            "status": "undetected",
            "selected": None,
            "blocks": len(blocks),
            "candidates": [],
            "profile": [],
            "reason": "At least three blocks are needed for a trend transition.",
        }
    else:
        with TemporaryDirectory(prefix="llm2decision-geometry-") as temp:
            cache = Path(temp) / "states.npz"
            np.savez(cache, h=hidden, g=grads)
            del hidden, grads
            policy = select_depth(**geometry.rebuild(cache))
    meta = {
        "method": "native-first-distinct-token",
        "languages": list(LANGS),
        "examples": len(records),
        "batch_size": batch_size,
        "device": str(
            device if device is not None else model.get_input_embeddings().weight.device
        ),
        "stream": stream,
        "max_prompt_tokens": max(len(ids) for ids, _ in records),
        "answer_ids": {lang: list(records[i][1]) for i, lang in enumerate(LANGS)},
    }
    return policy, weights, biases, meta
