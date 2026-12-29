"""Export one CPU decision model with its embedding, retained blocks and one head."""

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from .decision import KEYS, ROOT, read_policy
    from .panel import LANGS
else:
    from decision import KEYS, ROOT, read_policy
    from panel import LANGS


def export(key, out, policy_dir, source_dir=None, provenance=None):
    """Save a self-contained decision model and return its manifest."""
    if __package__:
        from .model import filemap
    else:
        from model import filemap
    from safetensors import safe_open
    from safetensors.torch import save_file

    out = Path(out).resolve()
    policy_dir = Path(policy_dir)
    if out.exists():
        raise FileExistsError("Choose a new export directory")
    src = Path(source_dir) if source_dir is not None else ROOT / "raw" / key
    policy, config = read_policy(key, policy_dir, src)
    depth = policy["selected"]
    with np.load(policy_dir / f"{key}_heads.npz", allow_pickle=False) as heads:
        w = heads["delta_w"][depth - 1 : depth]
        b = heads["delta_b"][depth - 1 : depth]
        if w.shape != (1, config["hidden_size"]) or b.shape != (1, len(LANGS)):
            raise ValueError("Head mismatch")

    groups = defaultdict(list)
    for name, shard in filemap(src).items():
        if name == "model.embed_tokens.weight":
            block = -1
        elif name.startswith("model.layers."):
            block = int(name.split(".")[2])
        else:
            continue
        if block < depth:
            groups[block].append((name, shard))
    if set(groups) != set(range(-1, depth)) or any(
        len(groups[i]) != 12 for i in range(depth)
    ):
        raise ValueError("Expected embedding and complete decoder blocks")

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "export"
        dst = stage / "raw" / key
        dst.mkdir(parents=True)
        for file in ("decision.py", "model.py", "panel.py", "requirements.txt"):
            shutil.copyfile(ROOT / file, stage / file)
        if (ROOT.parent / "LICENSE").is_file():
            shutil.copyfile(ROOT.parent / "LICENSE", stage / "LICENSE")
        elif __package__:
            from importlib.metadata import distribution

            license_text = distribution("llm2decision-depth").read_text("licenses/LICENSE")
            if license_text:
                (stage / "LICENSE").write_text(license_text, encoding="utf-8")
        (stage / "refit").mkdir()
        shutil.copyfile(policy_dir / f"{key}.json", stage / "refit" / f"{key}.json")
        shutil.copyfile(src / "tokenizer.json", dst / "tokenizer.json")
        config.pop("_name_or_path", None)
        config.pop("name_or_path", None)
        config["retained_layers"] = depth
        config["architectures"] = ["DecisionModel"]
        (dst / "config.json").write_text(json.dumps(config, indent=2))
        np.savez(
            stage / "refit" / f"{key}_heads.npz",
            delta_w=w,
            delta_b=b,
            retained_depth=depth,
        )

        mapping = {}
        total = 0
        for block in sorted(groups):
            name = (
                "embedding.safetensors"
                if block < 0
                else f"block-{block + 1:03}.safetensors"
            )
            tensors = {}
            for param, shard in groups[block]:
                with safe_open(str(src / shard), framework="pt", device="cpu") as f:
                    tensors[param] = f.get_tensor(param)
                mapping[param] = name
                total += tensors[param].numel()
            save_file(tensors, str(dst / name))
            del tensors
        index = dst / "model.safetensors.index.json"
        index.write_text(json.dumps({"weight_map": mapping}, indent=2))
        if provenance is None and source_dir is None:
            source = json.loads((ROOT / "models.json").read_text())[key]
            provenance = {"source": source["repo"], "revision": source["rev"]}
        provenance = provenance or {}
        info = {
            "key": key,
            "depth": depth,
            "full_blocks": policy["blocks"],
            "params": total + w.size + b.size,
            "source": provenance.get("source", "local"),
            "revision": provenance.get("revision"),
            "usage": f'python decision.py {key} --lang en "Is a giraffe a mammal?"',
        }
        (stage / "export.json").write_text(json.dumps(info, indent=2))
        stage.rename(out)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=KEYS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--policy-dir", type=Path, default=ROOT / "refit")
    args = parser.parse_args()
    print(json.dumps(export(args.key, args.out, args.policy_dir)))
