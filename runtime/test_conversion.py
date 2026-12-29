"""Opt-in smoke test with a local Qwen2.5-0.5B-Instruct BF16 checkpoint.

Run from the repository root after installing the package and runtime dependencies:
    python runtime/test_conversion.py /path/to/q25 --jobs 4
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
PROBE = """
import json, sys, torch
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from decision import DecisionModel
torch.set_num_threads(4)
model = DecisionModel("q25")
print(json.dumps([model.predict(q, lang) for lang, q in json.load(sys.stdin).items()]))
if "llm2decision" in sys.modules:
    raise RuntimeError("The export imported the installed selector package")
"""


def check_files(out, source):
    """Inspect real tensor headers as well as the declared weight map."""
    import numpy as np
    from safetensors import safe_open

    raw = out / "raw" / "q25"
    files = list(out.rglob("*"))
    if any(p.is_symlink() for p in files):
        raise AssertionError("The export contains symlinks")
    for p in files:
        if p.suffix in (".json", ".py") and str(source) in p.read_text(encoding="utf8"):
            raise AssertionError(f"Local checkpoint path leaked into {p.name}")
    index = json.loads((raw / "model.safetensors.index.json").read_text())["weight_map"]
    actual = {}
    shards = list(out.rglob("*.safetensors"))
    for path in shards:
        with safe_open(str(path), framework="pt") as tensors:
            for name in tensors.keys():  # noqa: SIM118 - safe_open does not support iteration
                if name in actual or path.parent != raw:
                    raise AssertionError(f"Duplicate or misplaced tensor {name}")
                actual[name] = path.name
    if actual != index or len(shards) != 16 or len(actual) != 1 + 15 * 12:
        raise AssertionError("Expected the embedding and exactly 15 complete blocks")
    if actual.pop("model.embed_tokens.weight") != "embedding.safetensors":
        raise AssertionError("Missing embedding")
    for i in range(15):
        keys = [name for name in actual if name.startswith(f"model.layers.{i}.")]
        if len(keys) != 12 or any(
            actual[k] != f"block-{i + 1:03}.safetensors" for k in keys
        ):
            raise AssertionError(f"Unexpected tensors for decoder block {i}")
    with np.load(out / "refit" / "q25_heads.npz", allow_pickle=False) as head:
        if (
            int(head["retained_depth"]) != 15
            or head["delta_w"].shape != (1, 896)
            or head["delta_b"].shape != (1, 8)
        ):
            raise AssertionError("Expected a single readout at depth 15")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    if not source.is_dir() or args.jobs < 1:
        parser.error("Provide a local checkpoint directory and a positive worker count")

    import numpy as np
    import torch

    from llm2decision import DecisionModel, convert

    torch.set_num_threads(4)
    rows = json.loads((ROOT / "panel.json").read_text(encoding="utf8"))
    queries = next(row["q"] for row in rows if row["split"] == "test")
    if len(queries) != 8:
        raise AssertionError("Expected eight translations")

    def predict(model):
        return [model.predict(q, lang=lang) for lang, q in queries.items()]

    with TemporaryDirectory() as temp:
        dest = Path(temp) / "decision"
        direct = predict(convert(source, output_dir=dest, jobs=args.jobs))
        check_files(dest, source)
        # Relocate the checkpoint before loading it in either context.
        moved = dest.rename(Path(temp) / "relocated")
        restored = predict(DecisionModel.from_pretrained(moved))
        result = subprocess.check_output(
            [sys.executable, "-I", "-c", PROBE],
            cwd=moved,
            input=json.dumps(queries).encode(),
        )
        independent = json.loads(result)
        for candidate in (restored, independent):
            for lang, a, b in zip(queries, direct, candidate, strict=True):
                if a["lang"] != lang or (a["depth"], a["total"]) != (15, 24):
                    raise AssertionError(
                        f"Unexpected retained depth or language for {lang}"
                    )
                for key in (
                    "lang",
                    "depth",
                    "total",
                    "parameters",
                    "positive",
                    "answer",
                ):
                    if a[key] != b[key]:
                        raise AssertionError(f"{lang} differs on {key}")
                np.testing.assert_allclose(
                    a["margin"], b["margin"], rtol=0, atol=1e-6, equal_nan=False
                )
        print(
            "PASS: 15/24 blocks, one readout, eight languages, direct/reloaded/standalone."
        )


if __name__ == "__main__":
    main()
