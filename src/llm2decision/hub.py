"""Publish and retrieve data-only decision checkpoints on the Hugging Face Hub."""

from __future__ import annotations

import json
from pathlib import Path

from ._runtime.panel import LANGS

# The installed package supplies the runtime. Never import downloaded Python.
_PATTERNS = [
    "export.json",
    "policy.json",
    "readout.npz",
    "backbone/config.json",
    "backbone/model*.safetensors",
    "backbone/model.safetensors.index.json",
    "tokenizer/*.json",
    "tokenizer/*.model",
    "tokenizer/*.txt",
    "tokenizer/*.jinja",
    "tokenizer/*.tiktoken",
    "tokenizer/*.vocab",
    "tokenizer/*.spm",
    "refit/*_heads.npz",
    "refit/*.json",
    "raw/*/config.json",
    "raw/*/tokenizer.json",
    "raw/*/model.safetensors.index.json",
    "raw/*/*.safetensors",
]


def snapshot(
    repo_id, *, revision=None, cache_dir=None, token=None, local_files_only=False
):
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=repo_id,
            repo_type="model",
            revision=revision,
            cache_dir=cache_dir,
            token=token,
            local_files_only=local_files_only,
            allow_patterns=_PATTERNS,
        )
    )


def files(root):
    """Return only expected export payloads. Do not upload adjacent local files."""
    from fnmatch import fnmatchcase

    root = Path(root)
    result = {}
    for path in root.rglob("*"):
        relative = path.relative_to(root).as_posix()
        if not path.is_file() or not any(
            relative.count("/") == p.count("/") and fnmatchcase(relative, p)
            for p in _PATTERNS
        ):
            continue
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("Publish a self-contained local export without symlinks.")
        result[relative] = path
    if "export.json" not in result:
        raise ValueError("Expected a local decision export")
    manifest = json.loads(result["export.json"].read_text())
    if manifest.get("backend") == "transformers":
        required = {
            "policy.json",
            "readout.npz",
            "backbone/config.json",
            "tokenizer/tokenizer_config.json",
        }
    else:
        key = manifest["key"]
        required = {
            f"refit/{key}.json",
            f"refit/{key}_heads.npz",
            f"raw/{key}/config.json",
            f"raw/{key}/tokenizer.json",
        }
    if not required.issubset(result) or not any(
        n.endswith(".safetensors") for n in result
    ):
        raise ValueError("Incomplete decision export")
    return result


def card(model, repo_id):
    return f"""---
library_name: llm2decision-depth
language: {json.dumps(LANGS)}
tags:
- text-classification
- llm2decision
---

# Binary decision model

This model keeps {model.depth} of {model.total_layers} blocks ({model.selection} selection)
and contains {model.num_parameters:,} parameters. Use the LLM2Decision package.
The signed score is uncalibrated. Candidate ranking evaluates each distinct option
separately. Verify suitability on the intended task and follow the base model's terms.

```python
from llm2decision import DecisionModel
m = DecisionModel.from_hub("{repo_id}")
print(m.binary("Is a whale a mammal?"))
```

[Code and installation](https://github.com/K0ykwon/LLM2Decision)
"""


def push(
    model,
    repo_id,
    *,
    private=True,
    token=None,
    commit_message="Upload decision checkpoint",
):
    from huggingface_hub import CommitOperationAdd, HfApi

    if model._model is None:
        raise RuntimeError("This decision model has been closed.")
    payload = files(model.path)
    api = HfApi(token=token)
    # A new target prevents mixing an older index or stale shards into the snapshot.
    repo = api.create_repo(
        repo_id=repo_id, repo_type="model", private=private, exist_ok=False
    )
    ops = [
        CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(path))
        for name, path in sorted(payload.items())
    ]
    ops.append(
        CommitOperationAdd(
            path_in_repo="README.md", path_or_fileobj=card(model, repo.repo_id).encode()
        )
    )
    return api.create_commit(
        repo_id=repo.repo_id,
        repo_type="model",
        operations=ops,
        commit_message=commit_message,
    )


def push_cli(argv):
    import argparse
    import sys

    from .conversion import DecisionModel

    parser = argparse.ArgumentParser(
        prog="llm2decision push",
        description="Create a new Hub model repository with a decision checkpoint.",
    )
    parser.add_argument("directory", type=Path)
    parser.add_argument("repo_id")
    parser.add_argument(
        "--public",
        action="store_true",
        help="Make the new repository public (default private)",
    )
    args = parser.parse_args(argv)
    try:
        with DecisionModel.from_pretrained(args.directory) as model:
            result = model.push_to_hub(args.repo_id, private=not args.public)
        print(result.commit_url)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"llm2decision push: {exc}", file=sys.stderr)
        return 2
    return 0
