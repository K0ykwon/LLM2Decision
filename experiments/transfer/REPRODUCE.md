# Reproduce the six-model transfer study

Run these blocks in order in one Bash shell from the repository root. Use Linux with Python 3.12, `curl`, `sha256sum` and a readable `/proc/self/io`. The checkpoints alone need about 11.4 GB. Choose a disk with extra room for dependencies, data and temporary arrays. Keep the [protocol](PROTOCOL.md) and the frozen depths in [panel.py](panel.py) unchanged when comparing results.

For a quick offline check with NumPy installed, run `OPENBLAS_NUM_THREADS=1 python experiments/transfer/replay.py --verify`. This rebuilds the accuracy and resource tables from the published per-item scores and timing samples. Use the steps below for fresh inference and timing.

## Set up an isolated run

```bash
set -euo pipefail
T=experiments/transfer
W="$(mktemp -d "$PWD/../llm2decision-run.XXXXXXXX")"
export W
echo "$W"
mkdir -p "$W"/{raw,data,heads,scores,timings,choices,tmp}
export TMPDIR="$W/tmp" HF_HOME="$W/hf" TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3.12 -m venv "$W/venv"
source "$W/venv/bin/activate"
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install '.[convert,bench]' -r runtime/requirements.txt \
  transformers==4.51.3 huggingface-hub==0.36.2 pyarrow==25.0.1
python -m pip freeze > "$W/packages.txt"
```

## Fetch the inputs

The [Qwen manifest](../../runtime/models.json) pins the three Qwen2.5-Instruct revisions and file digests. The other three checkpoints use the Hub revisions below. The panel builder downloads and checks three pinned Parquet files, then selects 96 examples each from BoolQ, AG News and CommonsenseQA. Keep the full dataset text and model weights local.

```bash
python - <<'PY'
import os
from pathlib import Path
from huggingface_hub import snapshot_download
from llm2decision._runtime.download import download

raw = Path(os.environ["W"]) / "raw"
for key in ("q25", "q15", "q30"):
    download(key, raw)
for key, repo, revision in [
    ("pythia", "EleutherAI/pythia-70m-deduped", "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c"),
    ("gpt2", "openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e"),
    ("smol", "HuggingFaceTB/SmolLM2-135M-Instruct", "12fd25f77366fa6b3b4b768ec3050bf629380bac"),
]:
    snapshot_download(repo, revision=revision, local_dir=raw / key,
        allow_patterns=["config.json", "generation_config.json", "model.safetensors",
                        "tokenizer*.json", "special_tokens_map.json", "vocab.json", "merges.txt"])
PY
python "$T/panel.py" "$W/data" "$W/raw/q25/tokenizer.json" "$W/rows.json"
test "$(sha256sum "$W/rows.json" | cut -d' ' -f1)" = "$(cat "$T/panel.sha256")"
export HF_HUB_OFFLINE=1
```

## Rebuild every readout and score the panel

The original run reused archived Qwen readouts. These commands rebuild them from the bundled calibration examples. The other models use the same topic-balanced estimator in [fit.py](fit.py). Pythia uses FP32. SmolLM2 uses BF16. The Qwen runtime computes in FP32 from BF16 weights. Scoring always uses the previously frozen depths, even if numerical differences change a newly computed calibration policy.

```bash
for key in q25 q15 q30; do
  python runtime/calibrate.py "$key" --source "$W/raw/$key" --out "$W/heads" --jobs 4
  mv "$W/heads/${key}_heads.npz" "$W/heads/$key.npz"
done
for key in pythia gpt2 smol; do
  extra=()
  if [[ $key == pythia ]]; then extra=(--fp32); fi
  python "$T/fit.py" "$W/raw/$key" "$W/heads/$key.npz" --threads 3 "${extra[@]}"
done
for key in pythia q25 gpt2 smol q15 q30; do
  workers=3
  if [[ $key == q15 ]]; then workers=5; fi
  if [[ $key == q30 ]]; then workers=7; fi
  python "$T/evaluate.py" "$key" "$W/raw/$key" "$W/heads/$key.npz" \
    "$W/rows.json" "$W/scores/$key.csv" --workers "$workers"
done
```

The separate [candidate trial](../../examples/candidate_trial.py) uses 20 English and Korean questions. Compare the Qwen one-step LM and selected head on the same candidate prompts. These results stay outside the 288-row transfer panel.

```bash
for key in q25 q15 q30; do
  python "$T/choices.py" "$key" "$W/raw/$key" "$W/heads/$key.npz" \
    "$W/choices/$key.json" --workers 2
done
```

## Time the models and summarize

Run each arm in its own process, sequentially on an idle CPU. Each arm warms up on three questions and times nine batch-one requests. Timing includes prompt encoding. The full-vocabulary one-step LM is the latency reference. The exact uniform-depth and adjacent-depth averages are accuracy controls only.

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
for key in pythia q25 gpt2 smol q15 q30; do
  for arm in lm auto ratio random full; do
    python "$T/speed.py" "$key" "$arm" "$W/raw/$key" "$W/heads/$key.npz" \
      "$W/rows.json" "$W/scores/$key.csv" "$W/timings/$key-$arm.json" --threads 4
  done
done
mkdir -p "$W/rotated"
for key in q30 q15 q25 gpt2 pythia smol; do
  python "$T/rotate.py" "$key" "$W/raw/$key" "$W/heads/$key.npz" \
    "$W/rows.json" "$W/scores/$key.csv" "$W/rotated/$key.json"
done
python "$T/replay.py" --scores "$W/scores" --timings "$W/timings" \
  --rotated "$W/rotated" --out "$W/report"
```

Read `$W/report/accuracy.csv` for task scores and paired intervals, and `$W/report/resources.csv` for latency, serial throughput, process peak RSS and tensor bytes. Check `agree` against nine and inspect `read_bytes` for storage I/O during timed calls. The separate order-balanced run holds all three configurations in a shared process and rotates their order within each task. It is used for timing only. See `$W/report/rotated.csv`. Tensor bytes exclude packaging overhead. Timings and near-zero decisions can vary across machines and numerical kernels.

## Measure standalone exports

Keep space for one additional checkpoint at a time. The Qwen example uses a regenerated policy and heads stored above. It will fail the depth check if a new calibration picked a different depth. The Transformers examples use the public converter. The original measurement used the existing automatic Transformers exports and freshly serialized Qwen prefixes with the archived policies. Tokenizer versions, auxiliary files and model cards can affect the exact byte counts.

```bash
mkdir -p "$W/exports"
for key in pythia gpt2 smol q25 q15 q30; do
  python - "$key" <<'PY'
import os, shutil, subprocess, sys, tempfile
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from llm2decision import convert
from llm2decision._runtime.export import export
import torch

key = sys.argv[1]
w = Path(os.environ["W"])
src = w / "raw" / key
with tempfile.TemporaryDirectory(dir=w) as tmp:
    compact = Path(tmp) / "compact"
    if key.startswith("q"):
        shutil.copyfile(w / "heads" / (key+".npz"), Path(tmp) / (key+"_heads.npz"))
        shutil.copyfile(w / "heads" / (key+".json"), Path(tmp) / (key+".json"))
        export(key, compact, Path(tmp), source_dir=src)
    else:
        dtype = torch.float32 if key == "pythia" else "auto"
        model = AutoModelForCausalLM.from_pretrained(
            src, local_files_only=True, torch_dtype=dtype, use_safetensors=True
        )
        tok = AutoTokenizer.from_pretrained(src, local_files_only=True)
        with convert(model, tok, output_dir=compact):
            pass
        del model, tok
    subprocess.run([
        sys.executable, "experiments/transfer/check_export.py",
        key, compact, w/"rows.json", w/"scores"/(key+".csv"), w/"exports"/(key+".json")
    ], check=True)
PY
done
```

The export check counts logical file bytes, excluding Python bytecode caches. It reopens the saved model and tests the first item of each task. Only the measurement JSON survives this temporary run. To keep the models, specify a persistent output directory in the [conversion example](../../README.md).
