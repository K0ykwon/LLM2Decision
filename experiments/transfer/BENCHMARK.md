# Measured CPU inference and saved models

One fresh process per setting, a shared Linux VM reporting Intel Xeon Platinum 8573C, four PyTorch CPU threads, batch size one. After three warmups each process handled the same nine prompts (three per task). The timer starts before tokenization and stops after calculating the margin. It excludes startup and calibration. QPS is the inverse mean time. The p95 estimate is sensitive to single slow calls in such a short sample. The models ran sequentially in the order Pythia, 0.5B, GPT-2, SmolLM2, 1.5B and 3B. The rows within each table show execution order.

The one-token baseline scores the full vocabulary at the final position once. Qwen reads BF16 weights and casts each block to FP32 for calculation. Its vocabulary projection is applied in chunks. The decision model skips that projection. The Qwen accuracy pass uses the equivalent difference of the two relevant vocabulary rows. The other models use Transformers, with Pythia and GPT-2 in FP32 and SmolLM2 in BF16. The results depend on this CPU implementation. A two-row LM scorer could reduce the baseline cost. GPU throughput requires separate measurements.

Peak RSS includes imports, model loading, touched weight pages, temporary buffers and warmup. Tensor size counts stored parameters, including the selected readout, counting tied tensors once. The two memory measures need not track one another. Disk read counts come from Linux process I/O counters over the nine timed requests. A zero count permits reads served out of the page cache.

The three Pythia runs at depth five are identical configurations. Their medians span 81.0–103.6 ms. Interpret small speed differences cautiously. See [all samples](timings/), the [machine-readable summary](resources.csv) and the [accuracy study](README.md).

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

## Qwen2.5 0.5B

| Method | Depth | Accuracy (%) | Median ms | p95 ms | QPS | Peak RSS MiB | Parameters (M) | Tensors MiB | Read MiB | Agree |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| One-token LM | 24 | 72.22 | 1,705.6 | 2,847.0 | 0.54 | 1,301 | 494.03 | 942.3 | 0.0 | 9/9 |
| Auto | 15 | 72.92 | 941.5 | 1,302.6 | 1.03 | 781 | 359.82 | 686.3 | 0.0 | 9/9 |
| 75% | 18 | 70.49 | 1,434.0 | 2,236.8 | 0.68 | 869 | 404.56 | 771.6 | 0.0 | 9/9 |
| Draw | 2 | 48.26 | 100.1 | 145.5 | 9.24 | 413 | 165.96 | 316.5 | 0.0 | 9/9 |
| Full head | 24 | 54.51 | 1,271.1 | 2,338.3 | 0.67 | 1,040 | 494.03 | 942.3 | 0.0 | 9/9 |

The [saved automatic export](exports/q25.json) contained 27 files totaling 693.1 MiB. Model shards occupied 686.3 MiB. Reloading the standalone checkpoint reproduced 3/3 held-out decisions.

## Qwen2.5 1.5B

| Method | Depth | Accuracy (%) | Median ms | p95 ms | QPS | Peak RSS MiB | Parameters (M) | Tensors MiB | Read MiB | Agree |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| One-token LM | 28 | 84.38 | 4,437.3 | 6,862.3 | 0.22 | 3,546 | 1,543.71 | 2,944.4 | 0.0 | 9/9 |
| Auto | 20 | 84.72 | 3,108.2 | 3,782.9 | 0.32 | 2,332 | 1,169.33 | 2,230.3 | 0.0 | 9/9 |
| 75% | 21 | 86.11 | 1,847.7 | 3,767.3 | 0.46 | 2,423 | 1,216.13 | 2,319.6 | 0.8 | 9/9 |
| Draw | 23 | 85.42 | 1,798.3 | 2,249.2 | 0.54 | 2,601 | 1,309.73 | 2,498.1 | 0.0 | 9/9 |
| Full head | 28 | 76.04 | 2,252.6 | 3,182.1 | 0.43 | 3,033 | 1,543.71 | 2,944.4 | 0.0 | 9/9 |

The [saved automatic export](exports/q15.json) contained 32 files totaling 2,237.1 MiB. Model shards occupied 2,230.3 MiB. Reloading the standalone checkpoint reproduced 3/3 held-out decisions.

## Qwen2.5 3B

| Method | Depth | Accuracy (%) | Median ms | p95 ms | QPS | Peak RSS MiB | Parameters (M) | Tensors MiB | Read MiB | Agree |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| One-token LM | 36 | 84.03 | 6,359.5 | 8,544.9 | 0.15 | 6,588 | 3,085.94 | 5,886.0 | 0.0 | 9/9 |
| Auto | 25 | 84.72 | 3,908.5 | 6,893.6 | 0.23 | 4,358 | 2,238.09 | 4,268.8 | 0.0 | 9/9 |
| 75% | 27 | 85.07 | 5,047.1 | 6,522.2 | 0.20 | 4,653 | 2,392.25 | 4,562.9 | 0.0 | 9/9 |
| Draw | 21 | 58.68 | 3,086.1 | 4,292.2 | 0.30 | 3,770 | 1,929.78 | 3,680.8 | 0.0 | 9/9 |
| Full head | 36 | 86.11 | 5,458.4 | 6,548.6 | 0.18 | 5,969 | 3,085.94 | 5,886.0 | 0.0 | 9/9 |

The [saved automatic export](exports/q30.json) contained 37 files totaling 4,275.6 MiB. Model shards occupied 4,268.8 MiB. Reloading the standalone checkpoint reproduced 3/3 held-out decisions.

## Pythia 70M

| Method | Depth | Accuracy (%) | Median ms | p95 ms | QPS | Peak RSS MiB | Parameters (M) | Tensors MiB | Read MiB | Agree |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| One-token LM | 6 | 50.00 | 81.6 | 155.0 | 10.71 | 788 | 70.43 | 268.7 | 0.0 | 9/9 |
| Auto | 5 | 50.00 | 81.0 | 98.8 | 12.34 | 626 | 41.52 | 158.4 | 0.0 | 9/9 |
| 75% | 5 | 50.00 | 88.5 | 376.0 | 6.97 | 626 | 41.52 | 158.4 | 0.0 | 9/9 |
| Draw | 5 | 50.00 | 103.6 | 425.3 | 5.69 | 626 | 41.52 | 158.4 | 0.0 | 9/9 |
| Full head | 6 | 48.26 | 79.2 | 118.1 | 11.94 | 644 | 44.67 | 170.4 | 0.0 | 9/9 |

The [saved automatic export](exports/pythia.json) contained 8 files totaling 161.8 MiB. Model shards occupied 158.4 MiB. Reloading the standalone checkpoint reproduced 3/3 held-out decisions.

## GPT-2

| Method | Depth | Accuracy (%) | Median ms | p95 ms | QPS | Peak RSS MiB | Parameters (M) | Tensors MiB | Read MiB | Agree |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| One-token LM | 12 | 45.49 | 286.5 | 620.1 | 2.78 | 934 | 124.44 | 474.7 | 0.0 | 9/9 |
| Auto | 5 | 51.04 | 205.8 | 302.2 | 4.57 | 599 | 74.83 | 285.4 | 0.0 | 9/9 |
| 75% | 9 | 48.61 | 256.5 | 632.5 | 3.30 | 714 | 103.18 | 393.6 | 0.0 | 9/9 |
| Draw | 7 | 50.00 | 337.2 | 737.0 | 2.48 | 659 | 89.00 | 339.5 | 0.0 | 9/9 |
| Full head | 12 | 51.39 | 313.6 | 461.4 | 2.92 | 792 | 124.44 | 474.7 | 0.0 | 9/9 |

The [saved automatic export](exports/gpt2.json) contained 10 files totaling 290.0 MiB. Model shards occupied 285.4 MiB. Reloading the standalone checkpoint reproduced 3/3 held-out decisions.

## SmolLM2 135M

| Method | Depth | Accuracy (%) | Median ms | p95 ms | QPS | Peak RSS MiB | Parameters (M) | Tensors MiB | Read MiB | Agree |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| One-token LM | 30 | 45.49 | 869.4 | 1,129.3 | 1.10 | 683 | 134.52 | 256.6 | 0.0 | 9/9 |
| Auto | 12 | 47.92 | 345.5 | 456.8 | 2.78 | 523 | 70.79 | 135.0 | 0.0 | 9/9 |
| 75% | 23 | 48.61 | 997.5 | 1,467.7 | 0.92 | 598 | 109.73 | 209.3 | 0.0 | 9/9 |
| Draw | 18 | 50.00 | 374.1 | 611.5 | 2.52 | 564 | 92.03 | 175.5 | 0.0 | 9/9 |
| Full head | 30 | 46.18 | 646.9 | 827.3 | 1.57 | 645 | 134.52 | 256.6 | 0.0 | 9/9 |

The [saved automatic export](exports/smol.json) contained 10 files totaling 139.6 MiB. Model shards occupied 135.0 MiB. Reloading the standalone checkpoint reproduced 3/3 held-out decisions.

## Agreement and storage

Agree counts matches with the batched prediction on exactly the same prompts, independent of whether the answer was correct. 270 of 270 timed decisions matched. Batch and single-item operations can differ slightly in numerical precision. Standalone reloads checked three inputs per automatic checkpoint (one per task), with 18/18 matches. These are cross-checks on the same questions. No new accuracy observations are added. The JSON files describe the measured checkpoints. The actual weights are excluded.
