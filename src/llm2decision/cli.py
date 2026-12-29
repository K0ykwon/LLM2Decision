"""Command-line interface for reproducible offline depth selection."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

from .selector import select_npz


def _save(path: Path, data: str) -> None:
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf8", delete=False) as tmp:
        staged = Path(tmp.name)
        try:
            tmp.write(data)
            tmp.close()
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Choose how many transformer blocks to retain."
    )
    parser.add_argument(
        "calibration", type=Path, help="NPZ file or a directory of NPZ files"
    )
    parser.add_argument(
        "--out", type=Path, help="Write one JSON policy per input to this directory"
    )
    parser.add_argument(
        "--json", action="store_true", help="Print all policy details as a JSON object"
    )
    args = parser.parse_args(argv)
    src = args.calibration
    files = sorted(src.glob("*.npz")) if src.is_dir() else [src]
    if not files:
        parser.error(f"No .npz files in {src}")
    records = {}
    for path in files:
        try:
            if path.suffix.lower() != ".npz":
                raise ValueError("Expected a .npz file.")
            result = select_npz(path)
            result["calibration_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            records[path.stem] = result
            if args.out:
                _save(
                    args.out / f"{path.stem}.json",
                    json.dumps(result, indent=2, allow_nan=False) + "\n",
                )
        except (OSError, ValueError, BadZipFile, EOFError) as exc:
            print(f"llm2decision: {path}: {exc}", file=sys.stderr)
            return 2
    if args.json:
        print(json.dumps(records, indent=2, allow_nan=False))
    else:
        for name, row in records.items():
            if row["selected"] is None:
                print(f"{name}: undetected ({row['reason']})")
            else:
                print(
                    f"{name}: keep {row['selected']}/{row['blocks']} blocks | candidates {row['candidates']}"
                )
    return 0
