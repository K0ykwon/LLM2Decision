# Qwen2.5 reference CPU runtime

For direct conversion of a model object, a Hub ID or a local path, see the [conversion guide](../docs/conversion.md). The commands below reproduce the original CPU experiments.

Run the selector on a frozen Qwen2.5-Instruct checkpoint, then export a smaller binary decision model. This optional runtime uses Linux, Python 3.12, curl and CPU PyTorch. Install the core package from the repository root first.

```bash
python -m pip install -e .
cd runtime
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python download.py q15
python calibrate.py q15 --out refit --jobs 4
python decision.py q15 --policy-dir refit --lang ko "기린은 포유류인가요?"
python export.py q15 --policy-dir refit --out compact
python compact/decision.py q15 --lang en "Is a giraffe a mammal?"
python check_export.py compact
```

| Key | Model | Original blocks | Reference cut |
|---|---|---:|---:|
| q25 | [0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | 24 | 15 |
| q15 | [1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | 28 | 20 |
| q30 | [3B](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) | 36 | 25 |

- `download.py` checks pinned model files against `models.json` under `raw/<key>/`. Allow roughly 1, 3.1 or 6.2 GB for original weights, plus room for temporary arrays and exported weights. Weights are downloaded separately. The respective model terms apply to checkpoints and derivatives.
- `calibrate.py` uses only the 96 fit items in the project's multilingual question panel. It computes states, first-answer logit-margin gradients, language geometry and topic-balanced mean-difference readouts. Temporary states are deleted. For existing aligned arrays use `--cache path/to/q15_fit.npz` with keys `h` and `g`, each shaped [96, 8, blocks + 1, hidden width]. The first depth is the embedding. Language order is en, zh, ja, ko, es, fr, de, ru.
- `refit/` contains a JSON policy, a per-depth readout archive and a calibration archive for the core selector. If the selector abstains, inference and export stop. Floating-point differences can affect small changes in cosine similarity.
- `decision.py` accepts one short binary question at a time. The prompt including four demonstrations must be shorter than 192 tokens. A positive margin produces the affirmative label. The margin is uncalibrated.
- `export.py` requires a new directory. It saves the embedding, retained blocks, selected readout, tokenizer and inference code. Copy the whole directory and use its bundled Python entry point with the runtime dependencies. The checkpoint uses a custom layout.
