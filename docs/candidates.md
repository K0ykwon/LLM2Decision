# Choose and rank answers

A converted model can answer a binary question or check several proposed answers with its existing linear head. The same methods work on both the Transformers and reference exports, including local exports created by v0.2.0. Install the package with the conversion dependencies to use this API.

```python
from llm2decision import DecisionModel

question = "Which tool measures temperature?"
choices = ["thermometer", "ruler"]

with DecisionModel.from_pretrained("compact") as decision:
    print(decision.binary("Is snow white?")["positive"])
    print(decision.score(question, "ruler"))
    print(decision.choose(question, choices)["candidate"])
    for row in decision.rank(question, choices):
        print(row["index"], row["candidate"], row["score"])
```

| Method | Return value |
| --- | --- |
| `binary(question, lang="en")` | The same dictionary as `predict`, including native `answer`, Boolean `positive` and signed `margin` |
| `score(question, candidate, lang="en")` | A float giving the binary margin for this proposed answer |
| `rank(question, candidates, lang="en")` | A list of dictionaries with the original zero-based `index`, `candidate` and `score`, sorted by descending score |
| `choose(question, candidates, lang="en")` | The first row of the ranking, even when every score is negative |

Use a nonempty, ordered iterable of nonblank strings. Ties retain input order, so the first candidate wins an exact tie. Repeated strings retain their original indices and share one computation per method call. Each distinct choice requires a separate forward pass through the retained blocks. If you need both the ranking and the winner, call `rank` once and use `rows[0]`.

## Prompts and interpretation

For an ordinary question the model evaluates each answer independently in the specified language. The English example above verifies “Which tool measures temperature? Is ‘ruler’ a correct answer?” The [templates](../src/llm2decision/candidates.py) cover English, Chinese, Japanese, Korean, Spanish, French, German and Russian. Pass `lang` to match the question and its choices. The default is English.

For a direct yes/no formulation, put the literal marker `{candidate}` in the question. Its occurrences are replaced with the candidate text. The model receives the resulting binary question without a second verification sentence.

```python
with DecisionModel.from_pretrained("compact") as decision:
    rows = decision.rank(
        "{candidate}의 주된 용도는 온도 측정인가요?",
        ["온도계", "나침반", "저울"],
        lang="ko",
    )
    print(rows[0])
```

The sign indicates the head's yes/no decision. The score is uncalibrated and depends on the model, language and wording. Compare alternatives for the same question. An automatic cut can discard information the task needs. For example, the five-block Pythia FP32 export scored *thermometer* at −0.0531 and *ruler* at −0.1001 on the opening question. The first candidate ranked higher, even though the binary head rejected both. Applications that permit abstention should decide how to handle such cases.

## Command line

```bash
llm2decision binary compact '눈은 흰색인가요?' --lang ko
llm2decision score compact 'Which tool measures temperature?' ruler
llm2decision choose compact 'Which tool measures temperature?' thermometer ruler --json
llm2decision rank compact '{candidate}의 주된 용도는 온도 측정인가요?' 온도계 나침반 저울 --lang ko --json
```

Plain `choose` prints the candidate text. Plain `rank` prints the original index, margin and candidate as tab-separated columns. Use `--json` for programmatic access, including candidates containing tabs or line breaks.

## Small integration trial

The [fixed example set](../examples/candidate_trial.py) has 10 original English questions and 10 different Korean questions. Six questions have two choices, six have three, and eight have four. Correct positions are balanced within each group. A uniform random choice has an expected 7 correct out of 20. Each [export](conversion.md#real-checkpoints) used the same default verification templates and scored 62 candidates. The questions were separate from calibration, and no examples were used to choose a depth, fit a head or tune a template.

```bash
python examples/candidate_trial.py ./compact --threads 1 > predictions.json
```

| Model | Retained | EN correct | KO correct | Total correct | Incorrect | Top ties |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B-Instruct | 15 / 24 | 7 / 10 | 6 / 10 | 13 / 20 | 7 | 0 |
| SmolLM2-135M-Instruct | 12 / 30 | 6 / 10 | 5 / 10 | 11 / 20 | 9 | 0 |
| GPT-2 | 5 / 12 | 2 / 10 | 5 / 10 | 7 / 20 | 13 | 0 |
| Pythia-70M-deduped FP32 | 5 / 6 | 6 / 10 | 3 / 10 | 9 / 20 | 11 | 0 |

See the [raw margins](../examples/candidate_scores.csv) in the original candidate order. All indices start at zero. Empty score cells correspond to absent options. Results were measured on CPU with one thread. The examples are small and manually written. They demonstrate API behavior and provide little evidence about accuracy on other tasks or languages. The two language subsets have different questions, so their scores cannot isolate a language effect.

## Paired Qwen comparison

The [batched comparison](../experiments/transfer/choices.py) uses the same 20 questions and 62 verification prompts as the integration trial. For each candidate, the full model computes the difference between the native affirmative and negative next-token logits. The automatic method applies the fixed decision head to the selected block from the same forward pass. Each method chooses its own highest-scoring candidate. This trial measures accuracy only. It runs the full backbone to collect both sets of scores, so its runtime cannot establish a speedup.

| Qwen2.5-Instruct | Retained | Full LM correct | Automatic correct | Only LM correct | Only automatic correct | Same winner |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [0.5B](../experiments/transfer/choices/q25.json) | 15 / 24 | 12 / 20 | 13 / 20 | 3 | 4 | 10 / 20 |
| [1.5B](../experiments/transfer/choices/q15.json) | 20 / 28 | 20 / 20 | 19 / 20 | 1 | 0 | 19 / 20 |
| [3B](../experiments/transfer/choices/q30.json) | 25 / 36 | 20 / 20 | 20 / 20 | 0 | 0 | 20 / 20 |

Neither method had an exact tie for first place. On 0.5B, the two methods picked different answers on half the questions even though their totals differed by just one. The 1.5B automatic head missed one Korean item. Both full 1.5B and full 3B reached the ceiling on these examples. This small, manually written set cannot establish accuracy gains or equivalence on harder tasks. Keep it separate from the [held-out binary evaluation](../experiments/transfer/PROTOCOL.md).

For the 0.5B automatic method, all 20 batched winners matched the separately loaded export in the integration trial. The largest absolute difference across its 62 candidate margins was approximately 4.04 × 10⁻⁶. This check compares the two implementations of the decision head. The full LM uses a different scoring function.

To run the comparison from the repository root, point the script at the original checkpoint and the all-depth heads produced by [reference calibration](../runtime/README.md).

```bash
python experiments/transfer/choices.py q25 runtime/raw/q25 runtime/refit/q25_heads.npz q25.json --workers 2
```
