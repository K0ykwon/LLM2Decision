# Convert a causal LM

Install with `python -m pip install '.[convert]'` from the repository root. Each call to `convert` returns a callable `DecisionModel`. A model ID, a local checkpoint directory or an existing model and tokenizer can serve as the source.

```python
from llm2decision import convert

# Automatic selection with an existing model and tokenizer
with convert(model, tokenizer) as decision:
    print(decision.depth, decision.total_layers, decision.selection)
    print(decision.policy["candidates"])
    print(decision("고래는 포유류인가요?", lang="ko"))
    decision.save_pretrained("whale-demo")
```

For a fully specified example, run the following in a new directory. The explicit depth exercises conversion even when the selector abstains.

```bash
llm2decision convert openai-community/gpt2 --depth 3 --out gpt2-three --json
llm2decision predict gpt2-three '서울은 대한민국의 수도인가요?' --lang ko --json
```

To ask the selector for a cut, omit `--depth`. To pin a Hub snapshot, use `--revision`. To run entirely offline, pass a local directory containing the checkpoint and tokenizer. After conversion, relocate the whole output directory and open it without the original model.

```python
from llm2decision import DecisionModel

with DecisionModel.from_pretrained("gpt2-three") as decision:
    result = decision("Is a whale a mammal?")
    print(result["positive"], result["answer"], result["margin"])
```

A positive margin selects the native affirmative answer. The margin is a signed linear score with no probability interpretation. The bundled languages are `en`, `zh`, `ja`, `ko`, `es`, `fr`, `de` and `ru`. Select a language explicitly for non-English questions.

## Input compatibility

The general path uses Transformers. Model IDs and directories load with `AutoModelForCausalLM` and `AutoTokenizer`, using safetensors weights and `trust_remote_code=False`. The model must meet these conditions.

- Its base exposes an ordered block sequence that can be shortened and saved separately from the vocabulary projection. Discovery examines module lists and sequential stacks. If there is ambiguity, pass `block_path="decoder.layers"`, `"layers"`, `"h"` or another path relative to `model.base_model`.
- The tokenizer can encode the panel and distinguish both answer alternatives in context in all eight languages. Some answers share one or more tokens. Calibration compares the next different token after the shared prefix. The exported classifier uses the same prefix.
- For automatic selection each distinct block runs once, returns a batch-first hidden tensor (possibly first in a tuple) of constant width, and allows differentiation of the answer margin. The selection rule needs at least three blocks. It can return no transition, in which case conversion raises a `ValueError` and writes no model.
- For a manual cut, specify an integer from one to one less than the block count. The readout is fit on the retained prefix with inference mode enabled. Manual conversion supports a two-block input and never substitutes its own depth after an unsuccessful automatic run.
- The truncated backbone and tokenizer must round-trip locally with `AutoModel` and `AutoTokenizer`. The converter checks the retained depth, parameter count, prompt tokens and a saved block output before publishing the directory. Shared recurrent blocks, custom code, distributed offloading and quantization wrappers may need adapters.

Model IDs load on CPU. To calibrate on a GPU, pass a compatible model already on that device and its tokenizer. Lower `batch_size` (CLI `--batch-size`, default 8) to reduce activation memory. The automatic fit uses the original model, gradients of hidden states and a temporary cache. Budget memory for a copy of the retained prefix during conversion. The exported model opens on CPU.

## Files and reproducibility

The general export contains a shortened `backbone/`, a `tokenizer/`, a single `readout.npz` with a shared vector and eight offsets, a `policy.json` and an `export.json` manifest. Keep the installed package for inference. The output has no separate LM head. Tied input embeddings remain necessary. The classifier reads the raw output of the last retained block before any model-wide final normalization. Standard backbone files may contain a final normalization or projection needed to reopen that architecture.

On Linux, three exact Qwen2.5-Instruct snapshots can use the [reference CPU implementation](../runtime/README.md). The short aliases `q25`, `q15`, `q30`, their full Hub IDs with curl available, and matching verified local snapshots take this path by default. It includes a standalone inference script. An in-memory model, an explicit revision, a custom tokenizer, a block path or a manual depth uses Transformers. The `backend` property identifies the chosen implementation. Different floating-point kernels can change small steps in the two curves.

## Checks

`python -m unittest discover -s tests -v` exercises compact, randomly initialized GPT-2, Llama, OPT, GPT-NeoX, Qwen2 and Gemma 2 configurations when the conversion dependencies are installed. Tests compare the retained block's raw output against the same block in the original before and after serialization. Separate tests cover the direct API, a one-block result, offline prediction, preserving the caller's model and abstention.

## Real checkpoints

All automatic runs used the same 96 calibration questions and eight languages. No downstream score entered selection. Click a candidate list for the measured policy. The last column counts how often *any* valid transition appeared when leaving out one language at a time. Different depths can minimize the loss on different runs.

| Checkpoint | Calibration | Candidates | Retained | Export parameters | Valid language omissions |
| --- | --- | --- | ---: | ---: | ---: |
| [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) | Transformers BF16 | [12–14, 17–20](checkpoints/smollm2-bf16.json) | 12 / 30 | 70,793,864 | 8 / 8 |
| [GPT-2](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e) | Transformers FP32 | [3, 5, 7](checkpoints/gpt2.json) | 5 / 12 | 74,825,480 | 8 / 8 |
| [Pythia-70M-deduped](https://huggingface.co/EleutherAI/pythia-70m-deduped/tree/e93a9faa9c77e5d09219f6c868bfc7a1bd65593c) | Transformers FP32 | [5](checkpoints/pythia-fp32.json) | 5 / 6 | 41,519,112 | 1 / 8 |
| [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) | CPU reference | 14, 15 | 15 / 24 | 359,821,320 | 8 / 8 |

The SmolLM2, GPT-2 and Pythia conversions used the Transformers implementation on CPU with Python 3.12, PyTorch 2.5.1 and Transformers 4.51.3. The source models had 134,515,008, 124,439,808 and 70,426,624 parameters respectively. Pythia has separate input and output embeddings, so removing its vocabulary projection accounts for much of the reduction. The saved models reproduced the decision margins computed from the corresponding original block on one input translated into eight languages. This checks serialization. Task accuracy requires a separate evaluation.

The selected Pythia depth was especially sensitive to language choice. Its exported classifier also answered “아니요” to “고래는 포유류인가요?” in a separate spot check. The CPU run with Pythia in its native FP16 was stopped for runtime reasons. The table reports the completed FP32 run. The [six-model transfer study](../experiments/transfer/) reports downstream accuracy for all three additional checkpoints alongside the three Qwen sizes. The [earlier study](../experiments/README.md) covers Qwen only.

The GPT-2 example with `--depth 3` above is a separate manual run. It kept 60,649,736 parameters and returned a Korean decision after reloading in a fresh process. The reference Qwen export also matched across eight languages when loaded with its standalone script.

To reproduce the Pythia run, load its weights in FP32 before conversion. Use a fresh output directory.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from llm2decision import convert

source = "EleutherAI/pythia-70m-deduped"
revision = "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c"
tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
model = AutoModelForCausalLM.from_pretrained(
    source, revision=revision, torch_dtype=torch.float32, use_safetensors=True
).eval().requires_grad_(False)
decision = convert(model, tokenizer, output_dir="pythia-decision")
print(decision.depth, decision.policy["valid_omissions"])
```
