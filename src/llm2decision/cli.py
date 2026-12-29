"""Command-line interface for depth selection, conversion and inference."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from subprocess import CalledProcessError
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

from ._runtime.panel import LANGS
from .conversion import DecisionModel, _require_runtime, convert
from .selector import select_npz

_MODEL_COMMANDS = {
    "convert": "Turn a causal LM into a binary decision model.",
    "predict": "Answer a binary question.",
    "binary": "Answer a binary question (alias of predict).",
    "score": "Return the signed margin for one proposed answer.",
    "choose": "Return the top candidate, keeping input order for tied scores.",
    "rank": "List candidates from highest to lowest margin.",
}


def _infer(model, action, args):
    if action == "rank":
        rows = model.rank(args.question, args.candidates, lang=args.lang)
        return rows, "\n".join(
            f"{row['index']}\t{row['score']}\t{row['candidate']}" for row in rows
        )
    if action == "choose":
        row = model.choose(args.question, args.candidates, lang=args.lang)
        return row, row["candidate"]
    if action == "score":
        score = model.score(args.question, args.candidate, lang=args.lang)
        return {"candidate": args.candidate, "score": score}, str(score)
    row = model.binary(args.question, lang=args.lang)
    return row, row["answer"]


def _model_command(action, argv):
    build = action == "convert"
    parser = argparse.ArgumentParser(
        prog="llm2decision " + action,
        description=_MODEL_COMMANDS[action],
    )
    if build:
        parser.add_argument(
            "model",
            help="Hugging Face model ID or local checkpoint directory",
        )
        parser.add_argument(
            "-o",
            "--out",
            type=Path,
            default=Path("decision-model"),
            help="New export directory (default: decision-model)",
        )
        parser.add_argument("--cache-dir", type=Path, help="Checkpoint cache directory")
        parser.add_argument(
            "--batch-size",
            type=int,
            default=8,
            help="Calibration batch size for Transformers",
        )
        parser.add_argument(
            "--block-path", help="Stack relative to base_model, e.g. decoder.layers"
        )
        parser.add_argument(
            "--depth",
            type=int,
            help="Manual number of blocks to keep (default: select automatically)",
        )
        parser.add_argument("--revision", help="Hub revision for Transformers")
        parser.add_argument("--device", help="Conversion device, e.g. cpu or cuda:0")
        parser.add_argument(
            "--stream",
            action="store_true",
            help="Stream model blocks during conversion",
        )
        parser.add_argument(
            "--jobs", type=int, default=4, help="CPU workers for the reference runtime"
        )
    else:
        parser.add_argument(
            "directory", help="Exported directory or Hub namespace/model"
        )
        parser.add_argument(
            "question",
            help="Question text. For candidate commands, {candidate} enables direct substitution.",
        )
        if action in {"choose", "rank"}:
            parser.add_argument("candidates", nargs="+", help="Ordered answer choices")
        elif action == "score":
            parser.add_argument("candidate", help="One proposed answer")
        parser.add_argument("--lang", choices=LANGS, default="en")
        parser.add_argument(
            "--threads", type=int, default=4, help="CPU inference threads"
        )
    parser.add_argument(
        "--json", action="store_true", help="Output machine-readable JSON"
    )
    args = parser.parse_args(argv)
    try:
        if build:
            with convert(
                args.model,
                output_dir=args.out,
                jobs=args.jobs,
                cache_dir=args.cache_dir,
                batch_size=args.batch_size,
                depth=args.depth,
                block_path=args.block_path,
                revision=args.revision,
                device=args.device,
                stream=args.stream,
            ) as model:
                row = {
                    "directory": str(args.out),
                    "depth": model.depth,
                    "total": model.total_layers,
                    "parameters": model.num_parameters,
                    "selection": model.selection,
                    "backend": model.backend,
                }
                message = f"Saved {args.out} | kept {model.depth}/{model.total_layers} blocks | {model.num_parameters:,} parameters"
        else:
            if args.threads < 1:
                raise ValueError("threads must be positive.")
            _require_runtime()
            import torch

            torch.set_num_threads(args.threads)
            with DecisionModel.from_pretrained(args.directory) as model:
                row, message = _infer(model, action, args)
        print(
            json.dumps(row, ensure_ascii=False, allow_nan=False)
            if args.json
            else message
        )
    except (
        TypeError,
        AssertionError,
        CalledProcessError,
        OSError,
        ValueError,
        ImportError,
        RuntimeError,
        KeyError,
    ) as exc:
        print(f"llm2decision {action}: {exc}", file=sys.stderr)
        return 2
    return 0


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
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "push":
        from .hub import push_cli

        return push_cli(argv[1:])
    if argv and argv[0] in _MODEL_COMMANDS:
        return _model_command(argv[0], argv[1:])
    parser = argparse.ArgumentParser(
        description="Choose how many transformer blocks to retain, or convert a model directly.",
        epilog=(
            "Model commands (install the convert extra)\n"
            "  llm2decision convert ./my-checkpoint --out compact\n"
            "  llm2decision binary compact 'Is a whale a mammal?'  (also predict)\n"
            "  llm2decision score compact 'What color is snow?' white\n"
            "  llm2decision choose compact 'What color is snow?' red white blue\n"
            "  llm2decision rank compact 'What color is snow?' red white blue --json\n"
            "  llm2decision push compact user/model\n"
            "Run any command with --help for details."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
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
