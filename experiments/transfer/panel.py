"""Build a deterministic held-out English panel. Keep source text out of git."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

SOURCES = {
    "boolq": (
        "google/boolq/resolve/35b264d03638db9f4ce671b711558bf7ff0f80d5/data/validation-00000-of-00001.parquet",
        "52355d11524b4b874a9b9dcc278feb10f672d52c4f4eff9872e695ede59820f8",
    ),
    "ag_news": (
        "fancyzhx/ag_news/resolve/eb185aade064a813bc0b7f42de02595523103ca4/data/test-00000-of-00001.parquet",
        "71de87ec66bc5737752a2502204dfa6d7fe9856ade3ea444dc6317789a4f13fb",
    ),
    "commonsense_qa": (
        "tau/commonsense_qa/resolve/94630fe30dad47192a8546eb75f094926d47e155/data/validation-00000-of-00001.parquet",
        "bdbd9bf9cc4d2349b24901038b2ab2f58e10e4e507ad2fd425dca55cd3cb6660",
    ),
}
MODELS = {
    "q25": (24, 15),
    "q15": (28, 20),
    "q30": (36, 25),
    "pythia": (6, 5),
    "gpt2": (12, 5),
    "smol": (30, 12),
}
ROOT = Path(__file__).resolve().parent
SEED = 20261229


def cuts(key):
    total, selected = MODELS[key]
    one = int(np.random.default_rng(SEED + list(MODELS).index(key)).integers(1, total))
    return {
        "lm": total,
        "full": total,
        "ratio": (3 * total + 2) // 4,
        "random": one,
        "auto": selected,
    }


def fetch(data, task):
    import pyarrow.parquet as pq

    link, digest = SOURCES[task]
    path = data / (task + ".parquet")
    if not path.is_file():
        data.mkdir(exist_ok=True, parents=True)
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "https://huggingface.co/datasets/" + link,
                "-o",
                str(path),
            ],
            check=True,
        )
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected dataset revision for {task}")
    return pq.read_table(path).to_pylist()


def format_row(task, row, rng):
    if task == "boolq":
        return (
            f"Passage: {row['passage']}\nQuestion: {row['question'].rstrip('?')}?",
            int(row["answer"]),
        )
    if task == "ag_news":
        return f"News: {row['text']}\nIs this news about sports?", int(
            row["label"] == 1
        )
    choices = row["choices"]
    correct = choices["label"].index(row["answerKey"])
    yes = int(rng.integers(2))
    idx = (
        correct
        if yes
        else int(rng.choice([i for i in range(len(choices["text"])) if i != correct]))
    )
    return f'{row["question"]}\nIs "{choices["text"][idx]}" the correct answer?', yes


def build(data, tokenizer_path):
    from llm2decision._runtime.panel import prepare
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    rng = np.random.default_rng(SEED)
    inputs = []
    seen = set()
    for task in SOURCES:
        rows = fetch(data, task)
        counts = [0, 0]
        for i in rng.permutation(len(rows)):
            row = rows[i]
            text, y = format_row(task, row, rng)
            text = " ".join(text.split())
            ident = row.get("passage", row.get("text", row.get("question")))
            if counts[y] >= 48 or ident in seen:
                continue
            try:
                pre, suf, _ = prepare(tokenizer, [text], "en")
            except ValueError:
                continue
            if len(pre) + len(suf[0]) > 160:
                continue
            seen.add(ident)
            inputs.append({"task": task, "source": int(i), "q": text, "y": y})
            counts[y] += 1
            if min(counts) == 48:
                break
        if counts != [48, 48]:
            raise RuntimeError((task, counts))
    return inputs


def load_rows(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != (ROOT / "panel.sha256").read_text().strip():
        raise ValueError("Panel has changed")
    return json.loads(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    rows = build(args.data, args.tokenizer)
    args.out.write_bytes(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode())
    print(hashlib.sha256(args.out.read_bytes()).hexdigest())
