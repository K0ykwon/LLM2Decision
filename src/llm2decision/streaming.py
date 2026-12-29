"""Activation checkpointing and host-to-device staging for calibration."""

from __future__ import annotations

import copy
import itertools
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


def _devices(device, source):
    """Resolve one device or an ordered list of distinct CUDA devices."""
    if device is None:
        return (source,)
    names = str(device).split(",")
    result = []
    for name in names:
        try:
            target = torch.device(name.strip())
        except (RuntimeError, ValueError) as error:
            raise ValueError(f"Invalid calibration device: {name!r}") from error
        if target.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA calibration requested but CUDA is unavailable."
                )
            i = (
                target.index
                if target.index is not None
                else torch.cuda.current_device()
            )
            if i >= torch.cuda.device_count():
                raise ValueError(f"CUDA device {i} is unavailable.")
            target = torch.device("cuda", i)
        elif target.type != "cpu" or len(names) != 1:
            raise ValueError(
                "Use cpu, cuda, cuda:N or a comma-separated list of CUDA devices."
            )
        if target in result:
            raise ValueError("Specify each CUDA device only once.")
        result.append(target)
    return tuple(result)


class _StagedBlock(nn.Module):
    """Keep block parameters on the host and materialize them only during execution."""

    def __init__(self, source, device):
        super().__init__()
        self.source = source
        self.target = device

    def __getattr__(self, name):
        # Some decoders inspect block metadata such as attention_type.
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("source"), name)

    def _call(self, *args, **kwargs):
        # functional_call restores the CPU parameter bindings when it exits,
        # including on the early return used by non-reentrant recomputation.
        state = {
            name: tensor.to(self.target, non_blocking=True)
            for items in (self.source.named_parameters(), self.source.named_buffers())
            for name, tensor in items
        }
        return torch.func.functional_call(self.source, state, args, kwargs)

    def forward(self, *args, **kwargs):
        if not torch.is_grad_enabled():
            return self._call(*args, **kwargs)
        # Recreate the active block on backward instead of saving all device
        # weights. The collector on this wrapper sees only the original pass.
        return checkpoint(
            self._call, *args, use_reentrant=False, preserve_rng_state=False, **kwargs
        )


def _replica(model, blocks, target, stream):
    """Create private module bindings without copying CPU parameter storage."""
    host = set()
    if stream:
        for block in blocks:
            host.update(id(t) for t in block.parameters())
            host.update(id(t) for t in block.buffers())

    def destination(tensor):
        if id(tensor) in host:
            if tensor.device.type != "cpu":
                raise ValueError(
                    "For streaming, start with a CPU model or checkpoint path."
                )
            return torch.device("cpu")
        return target

    # Preserve weight tying. Detach all parameters of the execution copy,
    # as only derivatives with respect to the residual stream are needed.
    memo = {
        id(p): nn.Parameter(p.detach().to(destination(p)), requires_grad=False)
        for p in model.parameters()
    }
    for buffer in model.buffers():
        memo[id(buffer)] = buffer.detach().to(destination(buffer), copy=True)
    if stream:
        for block in blocks:
            memo[id(block)] = _StagedBlock(copy.deepcopy(block, memo), target)
    replica = copy.deepcopy(model, memo)
    return replica, tuple(memo[id(b)] for b in blocks)


def _partitions(n, count, languages):
    """Split only between questions, keeping every translation together."""
    if n % languages:
        raise ValueError("Expected complete translation groups.")
    questions = n // languages
    if questions < count:
        raise ValueError("More devices than calibration questions.")
    offsets = [languages * ((i * questions) // count) for i in range(count + 1)]
    return [slice(a, b) for a, b in itertools.pairwise(offsets)]


def collect(
    extract,
    model,
    blocks,
    records,
    batch_size,
    *,
    languages,
    with_gradients,
    device,
    stream,
):
    """Run independent batches on each requested device, then restore panel order."""
    source = model.get_input_embeddings().weight.device
    targets = _devices(device, source)
    sections = _partitions(len(records), len(targets), languages)

    def run(target, section):
        context = torch.cuda.device(target) if target.type == "cuda" else nullcontext()
        with context, torch.inference_mode(False):
            if len(targets) == 1 and source == target and not stream:
                worker, layers = model, blocks
            else:
                worker, layers = _replica(model, blocks, target, stream)
            return extract(
                worker,
                layers if with_gradients else layers[-1:],
                records[section],
                batch_size,
                with_gradients=with_gradients,
            )

    if len(targets) == 1:
        return run(targets[0], sections[0])
    with ThreadPoolExecutor(max_workers=len(targets)) as pool:
        chunks = list(pool.map(run, targets, sections))
    hidden = np.concatenate([h for h, _ in chunks])
    grads = np.concatenate([g for _, g in chunks]) if with_gradients else None
    return hidden, grads
