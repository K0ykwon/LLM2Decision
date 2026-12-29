"""Inspect the two tie-breakers for a single geometry file."""

import argparse
from pathlib import Path

from llm2decision import select_npz

DEFAULT = Path(__file__).resolve().parents[1] / "experiments/calibration/q15.npz"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=DEFAULT)
    args = parser.parse_args()
    policy = select_npz(args.path)
    if policy["selected"] is None:
        print(policy["reason"])
        return
    print("blocks    worst mean regret    endpoint frequency")
    for row in policy["profile"]:
        if row["candidate"]:
            flag = "*" if row["selected"] else " "
            print(
                f"{flag}{row['depth']:>4} {row['worst_mean_regret']:>20.3f} {row['min_edge_support']:>21.1%}"
            )
    print(f"Keep {policy['selected']} of {policy['blocks']} blocks.")


if __name__ == "__main__":
    main()
