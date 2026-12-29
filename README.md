# LLM2Decision

[한국어](README.ko.md) · [Method](docs/method.md) · [Experiments](experiments/README.md) · [CPU runtime](runtime/README.md)

**Convert a causal language model into a smaller model that answers binary questions, scores candidates and ranks choices.** It finds the decoder blocks, chooses a depth from multilingual representations and gradients, then saves the retained blocks with a linear decision head. The original model stays intact. Inference uses the exported checkpoint alone and generates no tokens.

[Six-model benchmark](experiments/transfer/) · [Candidate ranking](docs/candidates.md) · [Streaming calibration](docs/streaming.md) · [Hub exports](docs/hub.md)

On 288 held-out English questions, the three Qwen2.5-Instruct sizes averaged 80.79% with automatic cuts, 80.21% with the one-token LM and 80.56% with a 75% cut. Automatic cuts saved another 1–3 blocks. The accuracy difference versus 75% was +0.23 points (95% interval −1.62 to +2.08). GPT-2, Pythia and SmolLM2 remained near chance.

On a shared four-thread CPU run, the three Qwen cuts beat the one-token LM on 26 of 27 timed requests. The ratio of median latencies was 1.62–1.69× when rotating execution order. Isolated process peak RSS fell 34–40%. Each model had just nine timed prompts. See [both timing runs and their limitations](experiments/transfer/BENCHMARK.md).

## Convert a model

Use Python 3.10 or later. The distribution name is `llm2decision-depth`. Another project uses the same Python import name on PyPI, so use a fresh virtual environment.

Install the wheel from [v0.3.0](https://github.com/K0ykwon/LLM2Decision/releases/tag/v0.3.0) in a fresh environment.

```bash
python -m pip install "llm2decision-depth[convert] @ https://github.com/K0ykwon/LLM2Decision/releases/download/v0.3.0/llm2decision_depth-0.3.0-py3-none-any.whl"
```

For the experiment scripts or development, install from the repository.

```bash
git clone https://github.com/K0ykwon/LLM2Decision.git
cd LLM2Decision
python -m venv .venv
source .venv/bin/activate
python -m pip install '.[convert]'
```

If you already have a Transformers causal LM and its tokenizer in memory, pass them directly.

```python
from llm2decision import convert, DecisionModel

decision = convert(model, tokenizer, output_dir="compact")
print(decision.depth, decision.total_layers, decision.num_parameters)
print(decision("Is a whale a mammal?")["answer"])
decision.close()

# In another process, with the original checkpoint offline
loaded = DecisionModel.from_pretrained("compact")
print(loaded("서울은 대한민국의 수도인가요?", lang="ko"))
print(loaded.choose("Which city is in Japan?", ["Tokyo", "Lima", "Rome"]))
```

You can also pass a Hugging Face ID or local directory as the first argument and omit the tokenizer. Choose a fresh output directory. Without `output_dir`, the result owns a temporary export. Call `decision.save_pretrained("my-model")` to keep it.

For a complete run from a model ID, try the following. The [checkpoint notes](docs/conversion.md#real-checkpoints) include the observed cuts and the exact model revisions.

```bash
llm2decision convert openai-community/gpt2 --out compact
llm2decision predict compact 'Is a whale a mammal?' --lang en --json
```

Automatic selection uses 96 bundled calibration questions in eight languages. It can abstain. When it does, the converter reports the reason and leaves the destination absent. To choose a depth yourself, pass `depth=k` or `--depth k`. This fits the readout directly on the first *k* blocks without gradient calculations and records `selection="manual"`.

### Which models can I use?

The converter discovers the block stack by structure. There is no model-name or parameter-count cutoff. For ambiguous stacks, set `block_path` relative to `model.base_model`, for example `"decoder.layers"`. Hub and directory inputs use safetensors and disable remote code. The decoder must be reloadable with `AutoModel` and its tokenizer must distinguish the native answer pairs. Automatic selection requires differentiable next-token logits and one pass through each block. See [conversion details and tested checkpoints](docs/conversion.md).

## Score, choose and deploy

| Task | Call |
| --- | --- |
| Binary decision | `decision.binary(question)` |
| One candidate's signed margin | `decision.score(question, candidate)` |
| Highest-scoring candidate | `decision.choose(question, candidates)` |
| All candidates, ranked | `decision.rank(question, candidates)` |

Each distinct answer is checked once with the existing readout. List length can vary, and the signed score is uncalibrated. See the [candidate API and 20-question trial](docs/candidates.md).

- [GPU calibration and block streaming](docs/streaming.md) explains `--device cuda:0,cuda:1 --stream` and memory use. Exported inference runs on CPU.
- [Hugging Face Hub](docs/hub.md) covers uploading and reopening decision checkpoints. New repositories default to private visibility.
- The [held-out evaluation protocol](experiments/transfer/PROTOCOL.md) compares full depth, a fixed fraction, random cuts and equal-cost adjacent depths.

## How many blocks are retained?

Automatic conversion retained 12 of 30 blocks on SmolLM2-135M-Instruct, 5 of 12 on GPT-2 and 5 of 6 on Pythia-70M-deduped in FP32. Pythia only showed a transition in one of eight language omissions. The six-model results are [reported separately](experiments/transfer/) from the earlier Qwen study below.

![Across eight languages, the 1.5B model selects block 20 of 28 at the end of a minimum-loss region. The 3B model selects block 25 of 36 at its start.](docs/depth.svg)

The two lines show mean cosine similarity across language pairs. The shaded blocks minimize the trend loss. A dashed line marks the selected depth. The rule can choose either endpoint or an interior candidate.

## Replay the selector with NumPy

Run the six reference cuts and replay three downstream comparisons without downloading model weights.

```bash
python -m pip install .
llm2decision experiments/calibration/q15.npz
python examples/inspect_depth.py
python experiments/replay.py
```

The first command after installation prints `q15: keep 20/28 blocks | candidates [16, 17, 18, 19, 20]`. Run `llm2decision experiments/calibration --out policies` to write all six policies. Use `--json` to print every candidate's diagnostics.

```python
from llm2decision import select_npz

policy = select_npz("experiments/calibration/q30.npz")
if policy["selected"] is None:
    print(policy["reason"])
else:
    print(policy["selected"], policy["blocks"])  # 25 36
```

## How the selector works

1. At each block, measure cross-language agreement in positive–negative hidden-state contrasts and in gradients of the first distinct answer-token margin. The reference panel contains 96 labeled questions in eight languages.
2. Count joint non-increases before each possible cut and joint increases after it. A step where the two signals disagree adds no penalty. Keep every minimum, even when minima are separated.
3. Compare the extra loss of each candidate under 1,000 matched resamples of question groups and eight single-language omissions. Minimize the worse of the two averages. Break ties by endpoint frequency, then by shallower depth.

The rule returns `undetected` when there is insufficient evidence of a transition. It never uses downstream accuracy to choose a cut. See the [array format, equations and assumptions](docs/method.md).

## Earlier Qwen study on CoLA, QNLI and COPA

We fixed the cuts before scoring three new English tasks. Each task contributed 64 inputs. COPA used both answer orders of 32 sources. Full depth compares the two candidate first-token logits on the same prompts.

| Qwen2.5-Instruct | Kept | Full depth | 75% depth | Selected | Selected − full, 95% CI in pp |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.5B | 15 / 24 | 57.29% | 56.77% | 57.81% | +0.52 [−4.69, +5.73] |
| 1.5B | 20 / 28 | 63.54% | 60.94% | 64.06% | +0.52 [−4.69, +5.73] |
| 3B | 25 / 36 | 67.19% | 66.15% | 69.27% | +2.08 [−3.13, +7.29] |

All three intervals include zero. These small samples do not establish accuracy improvements or equivalence. The 3B model scored 70.31% at block 26, one block beyond the selected depth. The 75% baseline outperformed the selected 1.5B and 3B depths on two earlier evaluation panels. On the new COPA subset the selected 0.5B model always predicted the negative label.

[Replay the paired comparisons](experiments/README.md) or inspect [all 21 results](experiments/results.csv). The replay starts from measured calibration arrays and anonymized correctness scores. It does not rerun the original benchmarks.

## Development

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
python experiments/replay.py
OPENBLAS_NUM_THREADS=1 python experiments/transfer/replay.py --verify
python examples/plot_depth.py
```

Please include a small reproducible example with bug reports. Changes to depth selection should describe how they affect the reference cuts and keep evaluation labels out of calibration. For attribution see [CITATION.cff](CITATION.cff).

## License

The project code is available under the [MIT License](LICENSE). Model weights and external benchmark text are excluded. Original model and dataset terms apply separately. Source links are in the [runtime](runtime/README.md) and [experiment notes](experiments/README.md).
