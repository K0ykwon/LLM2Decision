"""Calibrate one Qwen2.5 model using only the 96 fit items in panel.json.

    JOBS=8 python3 calibrate.py q15 --out refit
    python3 calibrate.py q15 --cache cache/q15_fit.npz --out refit

Without --cache, place the chosen model under raw/<key>/ first. Tokenization,
hidden states and gradients are temporary. With --cache only NumPy is needed.
Outputs: <key>.json, <key>_heads.npz and calibration/<key>.npz under --out.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ.setdefault("MALLOC_ARENA_MAX", "3")

import numpy as np

import llm2decision as selector

if __package__:
    from . import geometry
else:
    import geometry

ROOT = Path(__file__).resolve().parent
SHAPES = {"q25": (24, 896), "q15": (28, 1536), "q30": (36, 2048)}


def fit_items():
    source = (ROOT / "panel.json").read_bytes()
    digest = "51d236ca86a6da880dfaf8daf548d23b78ba2cbddedf4361416489cc225e5a2d"
    if hashlib.sha256(source).hexdigest() != digest:
        raise ValueError("Calibration panel differs from the expected item order")
    return [r for r in json.loads(source) if r["split"] == "fit"]


def extract(key, items, work, jobs, source_dir, device="cpu"):
    from tokenizers import Tokenizer

    if __package__:
        from .engine import forward
        from .panel import tokenize_fit
    else:
        from engine import forward
        from panel import tokenize_fit

    tokenizer = Tokenizer.from_file(str(source_dir / "tokenizer.json"))
    rows = tokenize_fit(tokenizer, items)
    path = work / f"{key}_fit.npz"
    forward(
        key,
        rows,
        path,
        workers=jobs,
        cap=int(os.getenv("CAP", "550")),
        source_dir=source_dir,
        device=device,
    )
    return path


def mean_heads(source, items, key):
    """Topic-balanced shared direction, centered separately for each language."""
    layers, width = SHAPES[key]
    with np.load(source, allow_pickle=False) as z:
        h = z["h"]
    if h.shape != (len(items), 8, layers + 1, width):
        raise ValueError(f"Incompatible {key} fit cache, hidden shape {h.shape}")
    topics = [r["topic"] for r in items]
    names, ids, counts = np.unique(topics, return_inverse=True, return_counts=True)
    p = 1.0 / (len(names) * counts[ids])
    signs = 2 * np.asarray([r["y"] for r in items], dtype=np.float64) - 1
    if abs(p @ signs) > 1e-10:
        raise ValueError("Expected balanced calibration labels")
    w = np.empty((layers, width), dtype=np.float64)
    bias = np.empty((layers, 8), dtype=np.float64)
    for i in range(layers):
        # Index 0 of the output describes h1, the first block's residual output.
        x = h[:, :, i + 1, :].astype(np.float64).reshape(len(items), -1)
        center = (p @ x).reshape(8, width)
        contrast = ((2 * p * signs) @ x).reshape(8, width)
        w[i] = contrast.mean(axis=0)
        bias[i] = -center @ w[i]
    if not np.isfinite(w).all() or not np.isfinite(bias).all():
        raise ValueError("Nonfinite readout")
    return {"delta_w": w, "delta_b": bias}


def calibrate(key, source_dir, out, jobs=4, cache=None, device="cpu"):
    """Estimate the decision depth and heads from a checkpoint or cached h and g."""
    if key not in SHAPES:
        raise ValueError("Unsupported Qwen2.5-Instruct model")
    if jobs < 1:
        raise ValueError("jobs must be positive")
    out = Path(out).resolve()
    cache = Path(cache) if cache is not None else None
    calibration = out / "calibration" / f"{key}.npz"
    policy_file = out / f"{key}.json"
    head_file = out / f"{key}_heads.npz"
    if cache and cache.resolve() in (calibration, policy_file, head_file):
        raise ValueError("Use a separate output path to preserve the source cache")
    items = fit_items()
    with TemporaryDirectory(prefix="llm2decision-fit-") as tmp:
        source = cache or extract(key, items, Path(tmp), jobs, Path(source_dir), device)
        heads = mean_heads(source, items, key)
        arrays = geometry.rebuild(source)
    calibration.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(calibration, **arrays)
    policy = selector.select_npz(calibration)
    policy["calibration_sha256"] = hashlib.sha256(calibration.read_bytes()).hexdigest()
    np.savez_compressed(head_file, **heads)
    policy_file.write_text(
        json.dumps(policy, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    return policy


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("key", choices=SHAPES)
    parser.add_argument("--source", type=Path, help="Local checkpoint directory")
    parser.add_argument(
        "--cache", type=Path, help="Existing fit-only NPZ with raw h and g arrays"
    )
    parser.add_argument("--out", type=Path, default=Path("refit"))
    parser.add_argument(
        "--jobs",
        type=int,
        default=os.getenv("JOBS", "8"),
        help="Parallel extraction workers (default JOBS or 8)",
    )
    parser.add_argument(
        "--device", default="cpu", help="Calibration device (cpu, cuda or cuda:N)"
    )
    args = parser.parse_args()
    if args.cache is None:
        import torch

        # This isolated worker uses a pool of single-threaded CPU calls.
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    key, out = args.key, args.out.resolve()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    policy = calibrate(
        key,
        args.source or ROOT / "raw" / key,
        out,
        jobs=args.jobs,
        cache=args.cache,
        device=args.device,
    )
    print(
        key,
        policy["status"],
        "candidates",
        policy["candidates"],
        "depth",
        policy["selected"],
    )
    print(
        out / f"{key}.json",
        out / f"{key}_heads.npz",
        out / "calibration" / f"{key}.npz",
        sep="\n",
    )


if __name__ == "__main__":
    main()
