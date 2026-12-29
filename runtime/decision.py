"""Predict a binary decision using the retained Qwen2.5 blocks and one readout."""

import argparse
import json
import math
from pathlib import Path

from panel import DEMO, LANGS, prepare

ROOT = Path(__file__).resolve().parent
KEYS = ("q25", "q15", "q30")


def read_policy(key, directory):
    if key not in KEYS:
        raise ValueError("Unsupported Qwen2.5-Instruct model")
    policy = json.loads((directory / f"{key}.json").read_text())
    if policy["status"] != "selected":
        raise ValueError("No supported cut for this model")
    depth = policy["selected"]
    if (
        type(depth) is not int
        or depth not in policy["candidates"]
        or not 0 < depth < policy["blocks"]
    ):
        raise ValueError("Invalid retention depth")
    config = json.loads((ROOT / "raw" / key / "config.json").read_text())
    if config["num_hidden_layers"] != policy["blocks"]:
        raise ValueError("Backbone does not match policy")
    return policy, config


class DecisionModel:
    """Reuse a model for multiple questions. Process one request at a time."""

    def __init__(self, key, directory=None):
        from model import Runtime
        from tokenizers import Tokenizer

        directory = Path(directory or ROOT / "refit")
        policy, _ = read_policy(key, directory)
        self.tokenizer = Tokenizer.from_file(str(ROOT / "raw" / key / "tokenizer.json"))
        self.runtime = Runtime(key, policy["selected"], directory)
        self.key = key

    def predict(self, question, lang="en"):
        import torch

        if lang not in LANGS or not question.strip():
            raise ValueError("Provide a nonempty question and supported language")
        prefix, suffixes, _ = prepare(self.tokenizer, [question], lang)
        ids = torch.tensor([prefix + suffixes[0]], dtype=torch.int64)
        score = self.runtime.score(ids, lang)
        if not math.isfinite(score):
            raise ValueError("Nonfinite margin")
        return {
            "backbone": self.key,
            "lang": lang,
            "depth": self.runtime.L,
            "total": self.runtime.total,
            "parameters": self.runtime.params,
            "margin": score,
            "positive": score > 0,
            "answer": DEMO[lang][0 if score > 0 else 1].strip(),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=KEYS)
    parser.add_argument("question")
    parser.add_argument("--lang", choices=LANGS, default="en")
    parser.add_argument("--policy-dir", type=Path, default=ROOT / "refit")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    import torch

    torch.set_num_threads(args.threads)
    model = DecisionModel(args.key, args.policy_dir)
    print(json.dumps(model.predict(args.question, args.lang), ensure_ascii=False))
