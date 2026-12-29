"""Choose a fixed retained depth from paired multilingual calibration curves."""

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

_FIELDS = {"D", "g", "D_pairs", "g_pairs"}


def _cosines(values: ArrayLike) -> NDArray[np.float64]:
    x = np.asarray(values)
    if x.dtype.kind not in "fiu":
        raise ValueError("Expected real-valued numeric arrays.")
    x = x.astype(np.float64, copy=False)
    if not np.isfinite(x).all() or np.any(np.abs(x) > 1.00001):
        raise ValueError("Expected finite cosine similarities in [-1, 1].")
    return x


def trends(D: ArrayLike, g: ArrayLike) -> dict[str, NDArray]:
    """Score all possible cuts in parallel, one curve per row.

    Returns loss, vote, best, valid, edges and regret arrays. Columns of
    'vote' represent transitions. Other depth-indexed columns start at block 1.
    A zero change counts as a non-increase. No magnitude threshold is applied.
    """
    D, g = (np.atleast_2d(_cosines(x)) for x in (D, g))
    if D.ndim != 2 or D.shape != g.shape or D.shape[1] < 3 or not len(D):
        raise ValueError("Expected paired nonempty curves of equal length >= 3.")

    rising_D = (np.diff(D, axis=1) > 0).astype(np.int64)
    rising_g = (np.diff(g, axis=1) > 0).astype(np.int64)
    vote = rising_D + rising_g - 1

    # Moving the cut one step right subtracts the vote at that transition.
    initial = (vote == 1).sum(axis=1, keepdims=True)
    loss = initial - np.pad(vote.cumsum(axis=1), ((0, 0), (1, 0)))
    regret = loss - loss.min(axis=1, keepdims=True)
    valid = (regret[:, 0] > 0) & (regret[:, -1] > 0)
    best = (regret == 0) & valid[:, None]
    edges = np.zeros_like(best)
    rows = np.flatnonzero(valid)
    edges[rows, best[rows].argmax(axis=1)] = True
    edges[rows, loss.shape[1] - 1 - best[rows, ::-1].argmax(axis=1)] = True
    return {
        "loss": loss,
        "vote": vote,
        "best": best,
        "valid": valid,
        "edges": edges,
        "regret": regret,
    }


def _omissions(D, g, D_pairs, g_pairs):
    matrices = [_cosines(x) for x in (D_pairs, g_pairs)]
    if matrices[0].shape != matrices[1].shape or matrices[0].ndim != 3:
        raise ValueError("Expected two language-pair matrices of shape [L, N, N].")
    blocks, n, m = matrices[0].shape
    if n != m or n < 3 or blocks != D.shape[1]:
        raise ValueError("Need at least 3 languages and matching block counts.")
    i, j = np.triu_indices(n, 1)
    out = []
    for matrix, signal in zip(matrices, (D, g)):
        # Tolerances check floating point input consistency only.
        if not np.allclose(matrix, matrix.swapaxes(-2, -1), atol=2e-6):
            raise ValueError("Asymmetric language geometry.")
        pairs = matrix[:, i, j]
        if not np.allclose(pairs.mean(axis=1), signal[0], atol=2e-6, rtol=0):
            raise ValueError("Language pair means do not match the original curve.")
        out.append(
            np.stack([pairs[:, (i != k) & (j != k)].mean(axis=1) for k in range(n)])
        )
    return out


def _depths(mask: NDArray) -> list[int]:
    return (1 + np.flatnonzero(mask)).tolist()


def select_depth(
    D: ArrayLike, g: ArrayLike, D_pairs: ArrayLike, g_pairs: ArrayLike
) -> dict[str, Any]:
    """Select a one-based block count. Return selected=None when no cut is supported.

    D and g have shape [B+1,L]. The first row is the original estimate,
    followed by B matched resamples. D_pairs and g_pairs hold the original
    language-pair similarities at each block, in shape [L,N,N]. The result
    is JSON-serializable and includes all candidates and tie-breaking stages.
    """
    D, g = _cosines(D), _cosines(g)
    if D.ndim != 2 or D.shape != g.shape or len(D) < 2:
        raise ValueError("Need paired original curves and at least one resample.")
    full = trends(D, g)
    dropped = trends(*_omissions(D, g, D_pairs, g_pairs))
    mask = full["best"][0]
    candidates = _depths(mask)
    B, N = len(D) - 1, len(dropped["valid"])
    valid_boot = int(full["valid"][1:].sum())
    valid_drop = int(dropped["valid"].sum())
    result: dict[str, Any] = {
        "blocks": D.shape[1],
        "candidates": candidates,
        "selected": None,
        "bootstrap_n": B,
        "languages": N,
        "valid_bootstrap": valid_boot,
        "valid_omissions": valid_drop,
        "status": "undetected",
        "profile": [],
    }
    if not candidates or min(valid_boot, valid_drop) == 0:
        result["reason"] = (
            "no shared transition in original"
            if not candidates
            else "no transition detected in one perturbation group"
        )
        return result

    # Keep all comparisons exact using the common denominator B * N.
    den = B * N
    rb = full["regret"][1:].sum(axis=0)
    rl = dropped["regret"].sum(axis=0)
    sb = full["edges"][1:].sum(axis=0)
    sl = dropped["edges"].sum(axis=0)
    risk = np.maximum(rb * N, rl * B)
    support = np.minimum(sb * N, sl * B)
    stage1 = mask & (risk == risk[mask].min())
    stage2 = stage1 & (support == support[stage1].max())
    k = _depths(stage2)[0]

    # Descriptive baselines. Their positions never affect the automatic cut.
    votes = full["vote"][0]
    joint = int(np.flatnonzero(mask[:-1] & (votes == -1))[0] + 1)
    start = joint
    while start > 1 and votes[start - 2] == 0:
        start -= 1
    result.update(
        status="selected",
        selected=k,
        left=candidates[0],
        right=candidates[-1],
        joint=joint,
        disagreement=start + 1 if start < joint else None,
        ratio=(3 * D.shape[1] + 2) // 4,
        min_risk_depths=_depths(stage1),
        tied_depths=_depths(stage2),
        minimum_loss=int(full["loss"][0].min()),
        selected_risk=float(risk[k - 1] / den),
        selected_edge_support=float(support[k - 1] / den),
    )
    for h in range(D.shape[1]):
        result["profile"].append(
            {
                "depth": h + 1,
                "D": float(D[0, h]),
                "g": float(g[0, h]),
                "loss": int(full["loss"][0, h]),
                "candidate": bool(mask[h]),
                "bootstrap_regret": float(rb[h] / B),
                "language_regret": float(rl[h] / N),
                "worst_mean_regret": float(risk[h] / den),
                "bootstrap_edge_count": int(sb[h]),
                "language_edge_count": int(sl[h]),
                "min_edge_support": float(support[h] / den),
                "final_tie": bool(stage2[h]),
                "selected": h + 1 == k,
            }
        )
    return result


def select_npz(path: str | Path) -> dict[str, Any]:
    """Read a calibration archive without deserializing Python objects."""
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != _FIELDS or len(archive.files) != len(_FIELDS):
            raise ValueError("Supply exactly D, g, D_pairs and g_pairs.")
        return select_depth(**{name: archive[name] for name in _FIELDS})
