"""Time one Transformers calibration. Write a single JSON record to stdout."""

import argparse
import json
import os
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Local checkpoint directory or model ID")
    parser.add_argument("--revision")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--device", default="cpu", help="cpu, cuda:0 or cuda:0,cuda:1")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--block-path")
    parser.add_argument(
        "--dtype", choices=("auto", "float32", "bfloat16", "float16"), default="auto"
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import torch
    import transformers

    from llm2decision.hf import find_blocks
    from llm2decision.hf_calibration import fit
    from llm2decision.streaming import _devices

    targets = _devices(args.device, None)
    gpus = [device for device in targets if device.type == "cuda"]
    options = {
        "revision": args.revision,
        "local_files_only": args.local_files_only,
        "trust_remote_code": False,
    }
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model, **options)
    model = (
        transformers.AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=args.dtype, use_safetensors=True, **options
        )
        .eval()
        .requires_grad_(False)
    )
    path, blocks = find_blocks(model, args.block_path)

    # Both modes start with the already-loaded CPU source. Device placement
    # is part of the measured work, unlike checkpoint I/O and export.
    for device in gpus:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    policy, _, _, meta = fit(
        model,
        tokenizer,
        blocks,
        batch_size=args.batch_size,
        device=args.device,
        stream=args.stream,
    )
    for device in gpus:
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    result = {
        "model": args.model,
        "revision": getattr(model.config, "_commit_hash", None) or args.revision,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "dtype": str(model.dtype),
        "devices": [str(device) for device in targets],
        "mode": "stream" if args.stream else "resident",
        "batch_size": args.batch_size,
        "examples": meta["examples"],
        "block_path": path,
        "blocks": len(blocks),
        "status": policy["status"],
        "depth": policy["selected"],
        "reason": policy.get("reason"),
        "calibration_seconds": elapsed,
        "gpu_peak_allocated_bytes": {
            str(device): torch.cuda.max_memory_allocated(device) for device in gpus
        },
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
