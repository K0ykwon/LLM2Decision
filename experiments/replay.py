"""Recompute the six cuts and paired task comparisons from the released summaries."""

import csv
import hashlib
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np

from llm2decision import select_npz

HERE = Path(__file__).resolve().parent
# Regression expectations only. The selector sees only the NPZ at each call.
EXPECTED = {
    "q25": (24, [14, 15], 15),
    "q15": (28, [16, 17, 18, 19, 20], 20),
    "q30": (36, [25, 26, 27, 28], 25),
    "q3": (28, [16], 16),
    "gem": (26, [13, 14], 13),
    "deepseek": (28, [16, 18], 18),
}
TASKS = {"cola": ("A", "B"), "qnli": ("A", "B"), "copa": ("pair",)}
RULES = ("raw", "left", "disagreement", "right", "joint", "ratio", "selected")
MODELS = ("q25", "q15", "q30")


def replay_selection():
    folder = HERE / "calibration"
    lines = (folder / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    digests = {
        filename: digest for digest, filename in (line.split() for line in lines)
    }
    policies = {}
    for key, expected in EXPECTED.items():
        path = folder / f"{key}.npz"
        if hashlib.sha256(path.read_bytes()).hexdigest() != digests.get(path.name):
            raise ValueError(f"Calibration file changed: {path.name}")
        policy = select_npz(path)
        actual = policy["blocks"], policy["candidates"], policy["selected"]
        if actual != expected:
            raise ValueError(f"{key} selection changed: {actual} vs {expected}")
        policies[key] = policy
        print(f"{key:8} {actual[2]:2}/{actual[0]} retained, candidates {actual[1]}")
    return policies


def load_scores(path, columns):
    """Return per-task arrays indexed by stratum, source and method."""
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = ["task", "stratum", *columns]
        if sorted(reader.fieldnames or []) != sorted(fields):
            raise ValueError(f"Unexpected columns in {path.name}")
        rows = list(reader)
    if len(rows) != 160 or any(None in row or None in row.values() for row in rows):
        raise ValueError(f"Expected 160 complete source rows in {path.name}")

    tasks = []
    for task, strata in TASKS.items():
        groups = []
        for stratum in strata:
            scores = np.array(
                [
                    [float(row[name]) for name in columns]
                    for row in rows
                    if row["task"] == task and row["stratum"] == stratum
                ]
            )
            allowed = (0, 0.5, 1) if task == "copa" else (0, 1)
            if scores.shape != (32, len(columns)) or not np.isin(scores, allowed).all():
                raise ValueError(f"Bad scores for {task}/{stratum} in {path.name}")
            groups.append(scores)
        tasks.append(np.stack(groups))
    return tasks


def compare(key, policy):
    """Apply each rule at its fixed depth and pair all methods in every draw."""
    depths = {"raw": policy["blocks"], **{r: policy[r] for r in RULES[1:]}}
    lookup = {r: "raw" if r == "raw" else f"d{d}" for r, d in depths.items()}
    columns = list(dict.fromkeys(lookup.values()))
    tasks = load_scores(HERE / "paired" / f"{key}.csv", columns)
    accuracy = np.stack([task.mean(axis=(0, 1)) for task in tasks])
    macro = accuracy.mean(axis=0)
    selected = columns.index(lookup["selected"])

    rng = np.random.default_rng(2912294)
    boot = np.zeros((20_000, len(columns)))
    for task in tasks:
        for group in task:
            # Reuse source indices across methods. A COPA score already averages
            # both answer orders for its source.
            for batch in np.split(boot, 20):
                indices = rng.integers(len(group), size=(len(batch), len(group)))
                batch += group[indices].mean(axis=1) / (len(tasks) * len(task))

    for rule, column in lookup.items():
        j = columns.index(column)
        low, high = np.quantile(boot[:, selected] - boot[:, j], [0.025, 0.975])
        delta = macro[selected] - macro[j]
        yield rule, (depths[rule], *accuracy[:, j], macro[j], delta, low, high)


def percent(value):
    """Round as in the original results tables, including ties at the third decimal place."""
    scaled = Decimal(str(round(float(value) * 100, 10)))
    return scaled.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def main():
    policies = replay_selection()
    print("\nQwen2.5 paired accuracy differences, percentage points")
    print("Model  Comparator     Depth   Macro   Selected minus comparator [95% CI]")
    results = {}
    for key in MODELS:
        for rule, values in compare(key, policies[key]):
            results[key, rule] = values
            depth, _, _, _, macro, delta, low, high = values
            print(
                f"{key}    {rule:14} {depth:3}  {percent(macro):6.2f}%  "
                f"{percent(delta):+6.2f} [{percent(low):+6.2f}, {percent(high):+6.2f}]"
            )

    fields = ("depth", *TASKS, "macro", "selected_minus_rule", "lo95", "hi95")
    with (HERE / "results.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["key"], row["rule"]
            reference = [float(row[f]) for f in fields]
            np.testing.assert_allclose(
                results.pop(key), reference, atol=1e-11, rtol=0, err_msg=str(key)
            )
    if results:
        raise ValueError(f"Missing reference rows: {list(results)}")
    print("\nAll six selections and 21 result rows match the saved study.")


if __name__ == "__main__":
    main()
