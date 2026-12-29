"""Compare retained inference and independent export on a translated question."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROBE = """
import json, sys, torch
from decision import DecisionModel
from panel import LANGS
torch.set_num_threads(4)
model = DecisionModel(sys.argv[1], sys.argv[2])
q = json.load(sys.stdin)
print(json.dumps([model.predict(q[lang], lang) for lang in LANGS]))
"""


def probe(base, key, directory, question):
    result = subprocess.check_output(
        [sys.executable, "-c", PROBE, key, str(directory)],
        input=json.dumps(question).encode(),
        cwd=base,
    )
    return json.loads(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--policy-dir", type=Path, default=ROOT / "refit")
    args = parser.parse_args()
    dest = args.directory.resolve()
    manifest = json.loads((dest / "export.json").read_text())
    rows = json.loads((ROOT / "panel.json").read_text(encoding="utf8"))
    question = next(r["q"] for r in rows if r["split"] == "test")
    original = probe(ROOT, manifest["key"], args.policy_dir.resolve(), question)
    exported = probe(dest, manifest["key"], dest / "refit", question)
    if len(original) != 8 or len(exported) != 8:
        raise ValueError("Expected eight languages")
    gaps = []
    for a, b in zip(original, exported, strict=True):
        if (
            a["lang"] != b["lang"]
            or a["positive"] != b["positive"]
            or a["depth"] != b["depth"]
            or a["depth"] != manifest["depth"]
            or a["parameters"] != b["parameters"]
            or a["parameters"] != manifest["params"]
        ):
            raise ValueError(f"Export mismatch for {a['lang']}")
        gaps.append(abs(a["margin"] - b["margin"]))
    if max(gaps) > 1e-6:
        raise ValueError(f"Margin mismatch: {max(gaps)}")
    print(f"All eight predictions agree. Maximum margin difference: {max(gaps):g}")


if __name__ == "__main__":
    main()
