# Calibrate on CPU or GPU

Install the conversion dependencies with `python -m pip install '.[convert]'`. For CUDA, use a CUDA-enabled build of PyTorch. The device argument applies to conversion. Saved decision models reopen on CPU.

```python
from llm2decision import convert

# Full model weights and tokenizer are on the host.
decision = convert(
    model, tokenizer, device="cuda:0", stream=True,
    batch_size=4, output_dir="compact"
)
print(decision.depth, decision.total_layers)
```

With a local checkpoint or a Hugging Face model ID, the same options are available on the command line.

```bash
llm2decision convert ./checkpoint --device cuda:0 --stream --out compact
llm2decision convert ./checkpoint --device cuda:0,cuda:1 --stream --batch-size 4 --out compact-two
```

| Option | Execution |
| --- | --- |
| No device specified | Paths and Hub IDs start on CPU. An existing model uses its input embedding device. |
| `device="cuda:0"` | Batched calibration on one GPU. With enough memory, the general path can hold the whole model there. |
| `device="cuda:0,cuda:1"` | Independent workers divide calibration questions over both GPUs. Each worker receives all eight translations of its questions. |
| `stream=True` | Keep decoder weights on the CPU and stage individual blocks. On CPU this enables recomputation and avoids an extra copy of prefix parameters during export. |
| `batch_size=4` | At most four equal-length prompts per batch on each Transformers worker. Decrease it if activations exceed available memory. |

## Memory behavior

The Transformers path uses a private execution copy with frozen parameter bindings. In streaming mode, each block gets its parameters and buffers from host memory for the current batch. A non-reentrant PyTorch checkpoint recomputes the block during backpropagation so the saved graph can release device weights between blocks. Manual depth selection uses inference mode and skips recomputation. The converter reuses CPU parameter storage while serializing the retained prefix. The caller's model keeps its weights, training flags and gradient settings.

Allow host memory for the source checkpoint and calibration arrays. GPU memory still includes embeddings, the output projection, other layers outside the decoder stack, activation checkpoints and the active block's work space. Multiple GPUs each need those resources. A CPU source is required for streaming. Start from a checkpoint or an ordinary CPU model without distributed offloading hooks. Streaming adds data movement and repeated computation. Compare elapsed time and memory on your own hardware before deciding which mode to use.

After gathering states and gradients in their original order, all workers use the same multilingual selector and the same shared readout calculation. The CPU computes geometry only once. Differences in floating-point kernels can alter decisions close to tied trends. No depth is substituted when a run has no valid transition.

## Qwen reference runtime

The [pinned Qwen2.5 reference checkpoints](../runtime/README.md) always use layer-by-layer execution on CPU or a single CUDA device. The runtime opens only the current block's safetensors, processes the panel in batches and releases the block. Prefix and suffix key/value tensors are stored on the host. The reverse pass loads the blocks in reverse order and replays the last token. Only the two candidate vocabulary rows per input are needed for the gradient. This path uses `--jobs` for CPU workers and the `CAP` environment variable to target the number of suffix tokens per batch. Passing multiple CUDA devices, an in-memory model or an explicit revision selects the general Transformers implementation.

## Verification

```bash
python -m unittest discover -s tests -p 'test_streaming.py' -v
```

The suite checks resident and streamed hidden states and gradients, ordered question partitions, a nested OPT decoder and the reference block replay against direct Qwen2 autograd. CUDA tests run automatically on compatible systems. CPU tests cover the algorithm and serialization. They do not measure CUDA memory or throughput.

## Measure calibration

Run each mode in a fresh process using the same checkpoint, dtype, devices and batch size. These commands read a local safetensors checkpoint and write one JSON record per run.

```bash
python examples/benchmark_calibration.py ./checkpoint --device cpu --dtype float32 > cpu.json
python examples/benchmark_calibration.py ./checkpoint --device cuda:0 --batch-size 4 > resident.json
python examples/benchmark_calibration.py ./checkpoint --device cuda:0 --batch-size 4 --stream > streamed.json
python examples/benchmark_calibration.py ./checkpoint --device cuda:0,cuda:1 --batch-size 4 --stream > two-gpus.json
```

A Hub ID and `--revision` also work. Use `--local-files-only` to prevent downloads. The script always benchmarks the general Transformers implementation, including for Qwen. Timing starts with the model and tokenizer loaded on CPU. It includes prompt encoding, device transfers, forward and backward passes, readout fitting and depth selection. Every requested GPU is synchronized at both timing boundaries. Downloads, checkpoint loading, export and inference are excluded.

`gpu_peak_allocated_bytes` reports PyTorch's peak live tensor allocation per CUDA device during calibration. The CPU record has an empty map. Driver overhead and unused allocator reservations are outside this metric. Check `status` and `depth` alongside elapsed time. When selection abstains, the record includes a null depth and the reason.
