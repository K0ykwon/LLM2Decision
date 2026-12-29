"""Rebuild a selector calibration archive from engine.py's raw fit cache.

Usage: python3 geometry.py cache/q15_fit.npz rebuilt/q15.npz

Both h and g must use panel.json fit order, languages en zh ja ko es fr de ru
and shape [96,8,L+1,H]. Layer 0 is the embedding and is skipped. No evaluation
scores, previous calibration archives or selected depths enter this calculation.
"""

import argparse
import json
import os
from pathlib import Path

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
import numpy as np

PANEL = Path(__file__).resolve().parent / "panel.json"
N = 1000
PAIRS = np.triu_indices(8, 1)


def weights():
    rows = [
        r for r in json.loads(PANEL.read_text(encoding="utf8")) if r["split"] == "fit"
    ]
    if len(rows) != 96 or len({r["id"] for r in rows}) != 96:
        raise ValueError("Expected 96 distinct fit items")
    clusters = np.array([r["cluster"] for r in rows])
    labels = np.array([r["y"] for r in rows])
    topics = np.array([r["topic"] for r in rows])
    names = np.unique(clusters)
    groups = ["animal", "capital", "number"]
    if len(names) != 36 or not np.isin(labels, [0, 1]).all():
        raise ValueError("Expected 36 binary contrast clusters")
    membership = names[:, None] == clusters[None, :]
    if not np.array_equal(
        membership, membership & (topics == np.repeat(groups, 12)[:, None])
    ):
        raise ValueError("Expected 12 ordered clusters per topic")
    if np.any(membership @ (2 * labels - 1) != 0):
        raise ValueError("Every cluster must contain equal numbers of both labels")
    mean = membership.astype(np.float32) / membership.sum(
        axis=1, keepdims=True, dtype=np.float32
    )
    contrast = mean * np.where(labels == 1, 2, -2).astype(np.float32)
    # Resample 12 clusters per topic, keeping all translations and items together.
    # Row 0 counts each cluster once. The remaining rows share the same draws
    # across all layers and both features.
    rng = np.random.default_rng(291221)
    counts = np.ones((N + 1, 36), dtype=np.float32)
    for start in range(0, 36, 12):
        counts[1:, start : start + 12] = rng.multinomial(12, [1 / 12] * 12, size=N)
    return contrast, mean, counts


def curves(raw, coefficients, counts, matrix):
    if (
        raw.ndim != 4
        or raw.shape[:2] != (96, 8)
        or raw.shape[2] < 4
        or raw.shape[3] == 0
    ):
        raise ValueError("Expected shape [96,8,L+1,H]")
    L = raw.shape[2] - 1
    averages = np.empty((N + 1, L), dtype=np.float32)
    original = np.empty((L, 8, 8), dtype=np.float32)
    for layer in range(1, L + 1):
        states = np.ascontiguousarray(raw[:, :, layer, :], dtype=np.float32)
        if not np.isfinite(states).all():
            raise ValueError(f"Nonfinite input at layer {layer}")
        grouped = (coefficients @ states.reshape(96, -1)).reshape(36 * 8, -1)
        # Inner products indexed by (cluster, language, cluster, language).
        gram = (grouped @ grouped.T).reshape(36, 8, 36, 8)
        if matrix:
            # Each aligned contrast row occurs once per draw in flattened D.
            idx = np.arange(36)
            aligned = gram[idx, :, idx, :].reshape(36, 64)
            dots = (counts @ aligned).reshape(N + 1, 8, 8)
        else:
            # For the mean gradient take all cluster pairs, weighting both
            # indices. The constant averaging factor cancels in the cosine.
            blocks = gram.transpose(0, 2, 1, 3).copy().reshape(36, -1)
            first = (counts @ blocks).reshape(N + 1, 36, 8, 8)
            dots = np.einsum("bc,bcij->bij", counts, first)
        norms = np.sqrt(np.maximum(1e-24, np.diagonal(dots, axis1=1, axis2=2)))
        cosine = dots / norms[:, :, None] / norms[:, None, :]
        averages[:, layer - 1] = cosine[:, PAIRS[0], PAIRS[1]].mean(axis=-1)
        original[layer - 1] = cosine[0]
    if not np.isfinite(averages).all() or not np.isfinite(original).all():
        raise ValueError("Nonfinite calibration output")
    return averages, original


def rebuild(source):
    contrast, mean, counts = weights()
    with np.load(source, allow_pickle=False) as z:
        # Read one array at a time to limit peak memory on CPU.
        h = z["h"]
        shape = h.shape
        D, D_pairs = curves(h, contrast, counts, matrix=True)
        del h
        gradients = z["g"]
        if gradients.shape != shape:
            raise ValueError("Hidden states and gradients must have equal shapes")
        g, g_pairs = curves(gradients, mean, counts, matrix=False)
    return {"D": D, "g": g, "D_pairs": D_pairs, "g_pairs": g_pairs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.suffix != ".npz" or args.output.resolve() == args.fit.resolve():
        parser.error("Supply a separate .npz output path")
    result = rebuild(args.fit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **result)
    print(args.output, result["D"].shape[1], "layers,", N, "paired bootstrap samples")
