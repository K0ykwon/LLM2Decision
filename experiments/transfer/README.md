# Six backbones on three unseen tasks

**Does the multilingual cut beat a simple 75% rule?** The six-model mean difference was +0.41 percentage points, with a paired 95% interval of −1.04 to +1.85. The automatic method retained fewer blocks on five models and the same number on Pythia. On the three Qwen sizes it saved 3, 1 and 2 blocks beyond the 75% rule. This experiment does not resolve an accuracy advantage over that rule.

![Decision accuracy by retained depth. Qwen shows a late rise. Pythia, GPT-2 and SmolLM2 stay close to chance.](depths.svg)

## Accuracy

All columns are percentages on the **same 288 prompts**. LM compares the native Yes and No next-token logits. Full head uses the fitted decision rule after the final raw block. Each cut uses the same rule fitted at that depth. The "draw" column uses one seeded random depth per model. "Uniform" averages all proper nonempty prefixes exactly. "Adjacent" averages the two neighboring accuracies, with the same mean block count as the automatic cut.

| Backbone | Auto depth | LM | Full head | 75% | Draw | Uniform | Adjacent | Auto |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5 0.5B | 15/24 | 72.22 | 54.51 | 70.49 | 48.26 | 58.77 | 59.38 | 72.92 |
| Qwen2.5 1.5B | 20/28 | 84.38 | 76.04 | 86.11 | 85.42 | 65.74 | 85.07 | 84.72 |
| Qwen2.5 3B | 25/36 | 84.03 | 86.11 | 85.07 | 58.68 | 62.98 | 79.51 | 84.72 |
| Pythia 70M | 5/6 | 50.00 | 48.26 | 50.00 | 50.00 | 48.68 | 48.26 | 50.00 |
| GPT-2 | 5/12 | 45.49 | 51.39 | 48.61 | 50.00 | 51.67 | 53.65 | 51.04 |
| SmolLM2 135M | 12/30 | 45.49 | 46.18 | 48.61 | 50.00 | 49.17 | 49.65 | 47.92 |
| **All six** | | **63.60** | **60.42** | **64.81** | **57.06** | **56.17** | **62.59** | **65.22** |
| Qwen subset | | 80.21 | 72.22 | 80.56 | 64.12 | 62.50 | 74.65 | 80.79 |

The Qwen and SmolLM2 checkpoints are Instruct versions. Pythia is the deduped checkpoint. Exact revisions are in the [reproduction guide](REPRODUCE.md). From top to bottom, 75% cuts are 18, 21, 27, 5, 9 and 23. The six random draws are 2, 23, 21, 5, 7 and 18. All three Pythia cuts coincide.

| Automatic minus control, percentage points | Six-model mean [95% CI] | Qwen subset [95% CI] |
|---|---:|---:|
| One-token LM | +1.62 [−0.35, +3.53] | +0.58 [−1.04, +2.31] |
| Full decision head | +4.80 [+3.01, +6.60] | +8.56 [+6.37, +10.76] |
| 75% | +0.41 [−1.04, +1.85] | +0.23 [−1.62, +2.08] |
| Single random draw | +8.16 [+6.48, +9.78] | +16.67 [+14.00, +19.21] |
| Uniform expectation | +9.05 [+7.66, +10.43] | +18.29 [+16.28, +20.20] |
| Adjacent expectation | +2.63 [+1.33, +3.96] | +6.13 [+4.63, +7.58] |

Uniform sampling includes many weak early blocks. On 3B, block 24 scored 72.22%, block 25 scored 84.72% and block 26 scored 86.81%. The large advantage over the adjacent average comes from avoiding block 24. On 1.5B the 75% cut at 21 actually scored 1.39 points above the selected depth. The rule detects a transition without guaranteeing a local optimum.

## Where accuracy changes

Each cell shows one-token LM → automatic decision accuracy (%). The three tasks are equally weighted.

| Backbone | BoolQ | AG News sports | CommonsenseQA verification |
|---|---:|---:|---:|
| Qwen2.5 0.5B | 66.67 → 70.83 | 95.83 → 95.83 | 54.17 → 52.08 |
| Qwen2.5 1.5B | 79.17 → 80.21 | 97.92 → 97.92 | 76.04 → 76.04 |
| Qwen2.5 3B | 83.33 → 77.08 | 98.96 → 98.96 | 69.79 → 78.12 |
| Pythia 70M | 50.00 → 50.00 | 50.00 → 48.96 | 50.00 → 51.04 |
| GPT-2 | 53.12 → 54.17 | 35.42 → 50.00 | 47.92 → 48.96 |
| SmolLM2 135M | 34.38 → 39.58 | 48.96 → 48.96 | 53.12 → 55.21 |

3B lost six correct BoolQ answers and gained eight on CommonsenseQA. A small average change can conceal substantial task differences. The other three families started at or below 50% overall and remained close to chance. They show that the converter can run on different architectures. These results provide little evidence that the resulting classifiers would be useful there.

## Experimental scope

- Each of [BoolQ](https://huggingface.co/datasets/google/boolq), [AG News](https://huggingface.co/datasets/fancyzhx/ag_news) and [CommonsenseQA](https://huggingface.co/datasets/tau/commonsense_qa) contributed 96 distinct sources, 48 per label. The last two tasks use binary reformulations. Short English inputs only. Training-set exposure during pretraining is unknown.
- The [protocol](PROTOCOL.md) fixes the depths from prior multilingual calibration. No cross-validation on evaluation items, downstream training, or downstream depth selection. There are 288 sources shared by six models. Each paired bootstrap draw resamples sources within task and class and shares indices across models. The 20,000 draws hold the tasks, cuts and models fixed. The Qwen-only breakdown is exploratory. Intervals are unadjusted, with no equivalence margin.
- The Qwen runs reused archived heads. Heads for the three Transformers backbones were refit on the same 96 multilingual calibration items with frozen depths. Small numerical differences can arise from batching. The [candidate experiment](../../docs/candidates.md) is a separate English and Korean trial.
- [Per-item correctness](scores/) covers the LM and every nonempty prefix. [Accuracy tables](accuracy.csv) contain per-task scores and paired intervals as fractions. [Plot code](plot.py) regenerates the figure. The [reproduction guide](REPRODUCE.md) gives the exact commands. No weights or benchmark prose are distributed here.

## Timing with alternating execution order

During the first run the 20-block Qwen 1.5B was slower than the 21-block and 23-block cuts. To test sensitivity to run order we added a second timing pass after inspecting these results. It uses the same nine timed questions and thread count. For every question all three configurations run consecutively. Each runs first, second and third once per task. They share a process, with three warmup calls per configuration. Memory measurements come from the original isolated runs. These two passes have separate tables.

Speedup divides the one-token LM median by the automatic cut median. Paired speedup takes the median of the nine individual ratios. The last column counts prompts where the automatic model finished faster than the LM. Cache state, scheduling and virtualization still affect these measurements.

| Backbone | LM ms | Auto ms | 75% ms | Speedup | Paired speedup | Auto faster |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5 0.5B | 887.0 | 528.7 | 610.7 | 1.68× | 1.46× | 8/9 |
| Qwen2.5 1.5B | 3,982.8 | 2,361.4 | 2,708.5 | 1.69× | 1.56× | 9/9 |
| Qwen2.5 3B | 7,434.9 | 4,586.5 | 5,468.6 | 1.62× | 1.45× | 9/9 |
| Pythia 70M | 40.2 | 35.0 | 31.9 | 1.15× | 1.31× | 8/9 |
| GPT-2 | 259.9 | 80.3 | 162.6 | 3.24× | 2.77× | 9/9 |
| SmolLM2 135M | 587.9 | 216.1 | 426.3 | 2.72× | 2.73× | 9/9 |

All figures in milliseconds are medians. 162/162 predictions agreed with the batch evaluation. No storage reads were recorded during the six timed runs. See [samples and execution order](rotated/) and [p95, QPS and paired comparisons](rotated.csv).

## Inference and checkpoint size

These are the original, separately timed runs. One-token LM → automatic cut. Time is median batch-one latency. RSS is peak resident memory of the process. Export size includes the tokenizer and auxiliary files.

| Backbone | Median (ms) | Speedup | Peak RSS (MiB) | Tensor size (MiB) | Export (MiB) |
|---|---:|---:|---:|---:|---:|
| Qwen2.5 0.5B | 1,705.6 → 941.5 | 1.81× | 1,301 → 781 | 942.3 → 686.3 | 693.1 |
| Qwen2.5 1.5B | 4,437.3 → 3,108.2 | 1.43× | 3,546 → 2,332 | 2,944.4 → 2,230.3 | 2,237.1 |
| Qwen2.5 3B | 6,359.5 → 3,908.5 | 1.63× | 6,588 → 4,358 | 5,886.0 → 4,268.8 | 4,275.6 |
| Pythia 70M | 81.6 → 81.0 | 1.01× | 788 → 626 | 268.7 → 158.4 | 161.8 |
| GPT-2 | 286.5 → 205.8 | 1.39× | 934 → 599 | 474.7 → 285.4 | 290.0 |
| SmolLM2 135M | 869.4 → 345.5 | 2.52× | 683 → 523 | 256.6 → 135.0 | 139.6 |

Four CPU threads, three warmups and nine timed inputs per configuration. Timing includes tokenization and a full vocabulary projection for the LM. The same Pythia cut appears three times and shows timing noise. 3 of 30 configurations recorded storage reads during timing. The timed predictions matched 270/270 batched decisions. Reloaded automatic checkpoints matched 18/18 sampled decisions. [All five configurations per model, p95, QPS, raw memory and limitations](BENCHMARK.md).
