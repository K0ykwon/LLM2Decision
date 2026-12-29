# Replaying the depth study

See the [six-backbone transfer study](transfer/) for the newer BoolQ, AG News and CommonsenseQA evaluation. The commands below reproduce the earlier Qwen comparisons.

Run these commands from the repository root. Once installed, the replay works offline on CPU. It uses saved calibration measurements and paired prediction scores. It does not run inference or download weights.

```sh
python -m pip install .
python experiments/replay.py
```

The script checks the six calibration files against [their SHA-256 digests](calibration/SHA256SUMS), runs the selector, and verifies its decisions. Only then does it load the task scores, recompute the bootstrap intervals and check all 21 rows of [results.csv](results.csv). The original calculations used Python 3.12 and NumPy 2.3.5.

## Calibration

| Key | Backbone | Minimum-loss depths | Blocks kept |
|---|---|---|---|
| q25 | Qwen2.5-0.5B-Instruct | 14, 15 | 15/24 |
| q15 | Qwen2.5-1.5B-Instruct | 16–20 | 20/28 |
| q30 | Qwen2.5-3B-Instruct | 25–28 | 25/36 |
| q3 | Qwen3-0.6B | 16 | 16/28 |
| gem | Gemma 3 1B IT | 13, 14 | 13/26 |
| deepseek | DeepSeek-R1-Distill-Qwen-1.5B | 16, 18 | 18/28 |

Each NPZ contains the similarity curves `D` and `g` of shape (1001, L) and two language-pair matrices `D_pairs` and `g_pairs` of shape (L, 8, 8). Row zero holds the original estimates. The other rows are matched resamples of 36 groups of calibration items across three topics. All translations stay together. The eight languages are ordered en, zh, ja, ko, es, fr, de, ru. Depth counts completed transformer blocks, excluding embeddings.

## Transfer evaluation

The selector was developed with earlier task panels. The three Qwen2.5 cuts were fixed before running the English evaluation below. We used balanced, length-filtered subsets of [GLUE](https://huggingface.co/datasets/nyu-mll/glue) (CoLA and QNLI) and [SuperGLUE](https://huggingface.co/datasets/aps/super_glue) (COPA) validation data. Each task had 64 inputs and equal weight. These small samples cannot establish performance on the full benchmarks.

| Key | Full model | Selected | 75% depth | Selected − full, percentage points (95% CI) |
|---|---:|---:|---:|---:|
| q25 | 57.29% | 57.81% | 56.77% | +0.52 [−4.69, +5.73] |
| q15 | 63.54% | 64.06% | 60.94% | +0.52 [−4.69, +5.73] |
| q30 | 67.19% | 69.27% | 66.15% | +2.08 [−3.13, +7.29] |

All three intervals include zero. Neither superiority nor equivalence follows. The 3B model scored 70.31% at depth 26, one block deeper than the selector chose. Calibration stability is distinct from ranking depths by downstream accuracy.

### Reading the files

- Each [paired](paired/) CSV has one row per source. Columns record correctness for the full model (`raw`, first-token yes/no comparison) and each available decision head (`dK`, after K blocks). Each task and source uses the same prompt across methods. No prompts, source IDs, original labels or model parameters are included.
- CoLA and QNLI each have 64 sources split into two anonymous class strata of 32. COPA has 32 sources, half asking about causes and half about effects. Each COPA score averages two orders of the same alternatives, so it may be 0, 0.5 or 1.
- The bootstrap draws 32 sources with replacement from each stratum. All methods share each draw, and both COPA orders stay together. The replay takes the 2.5th and 97.5th percentiles of 20,000 differences in equal-weight task means, using seed 2912294. The intervals condition on the chosen tasks and depths without correction for multiple comparisons.
- [results.csv](results.csv) stores proportions. A positive difference favors the selected depth. `left` and `right` are the shallowest and deepest minimum-loss depths. `joint` is the first minimum followed by both signals failing to increase. `disagreement` is the first destination depth of the consecutive mixed transitions leading into that joint boundary. `ratio` rounds 75% of the blocks to the nearest integer with half ties up. Rules that select the same depth share a score column.
