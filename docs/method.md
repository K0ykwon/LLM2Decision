# Choosing a fixed depth

For each layer, the selector receives two measures of cross-language agreement. One describes how the representations separate affirmative and negative examples. The other describes how the next-token margin responds to changes in those representations. We ask when their joint upward trend ends.

## Geometry

The bundled panel uses 96 calibration questions grouped into 36 balanced contrast sets across number comparisons, capitals and animal classification. Every question has eight translations. Each language has four demonstrations and its own affirmative and negative labels. The final prompt position after block $l$ is $h_l$. The embedding output is excluded.

1. Within each contrast set, subtract the mean negative state from the mean positive state. Stack the 36 differences into one matrix per language. Compute the cosine similarity of the flattened matrices for each pair of languages. Average the 28 values to obtain $D_l$.
2. Take the gradient of the affirmative minus negative **first distinct token logit** with respect to $h_l$. Average within contrast sets, then across sets. Compute the pairwise cosine similarities of these mean gradients and average them to obtain $g_l$.
3. Draw 12 contrast sets with replacement within each topic, using identical draws for both signals, all layers and all translations. The released runs used 1,000 draws. Separately, omit each language once and recompute the two means from the remaining language pairs.

For the Transformers converter, tokenize both native answers with the complete prompt. Keep their common token prefix as context, then compare the first different IDs. This handles tokenizers that encode the same space or byte at the start of both alternatives. The pinned Qwen reference prompts already differ at the first answer token. The same context is used to extract the state during prediction.

Labels from the calibration panel determine the contrasts and the readout. The depth rule never sees downstream questions, target labels, predictions or accuracy.

## Decision rule

For each transition $i$ from block $i$ to $i+1$, count the signals that increase and subtract one. The resulting vote $v_i$ is +1 for two increases, 0 for a mixed step and −1 for two non-increases. A flat signal counts as a non-increase.

For a cut after block $k$ the loss counts two kinds of exceptions.

$$
E(k) = \sum_{i<k} [v_i=-1] + \sum_{i\ge k} [v_i=+1].
$$

The formula can be evaluated for all depths with a cumulative sum since $E(k+1)=E(k)-v_k$. Keep every global minimizer, including separated minima. Require a strict improvement over both constant trends, represented by $E(1)$ and $E(L)$. The rule can abstain.

For each perturbation $s$ compute excess loss $r_s(k)=E_s(k)-\min_j E_s(j)$. Rank the original candidates in this order.

1. Minimize the larger of the two mean excess losses, one for contrast resampling and one for language omission.
2. For each group compute the fraction of runs where the depth was either the shallowest or deepest valid minimizer. Maximize the smaller fraction.
3. Break remaining ties by retaining fewer blocks.

An unsuccessful run contributes its excess loss and zero endpoint hits. If the original curve has no valid transition, or if either group has no valid run, the result is `undetected`. There is no fallback depth. Both tie-breaks compare integer numerators over a common denominator. The cosine consistency checks are separate from the direction rule.

## Input and output

| NPZ key | Shape | Contents |
| --- | --- | --- |
| `D`, `g` | (B + 1, L) | Original in row 0, then B matched resamples |
| `D_pairs`, `g_pairs` | (L, N, N) | Original symmetric language cosine matrices |

Use B ≥ 1, N ≥ 3 and L ≥ 3. The mean of the strict upper triangle must match the corresponding original signal. Save only these four numeric arrays. Python object deserialization is disabled.

```python
import numpy as np
from llm2decision import select_depth

with np.load("experiments/calibration/q30.npz", allow_pickle=False) as geometry:
    result = select_depth(**geometry)
print(result["candidates"], result["selected"])
```

The full JSON records losses, group means, counts, finalists and comparison depths. An undetected result contains a reason and a null selection. The `disagreement` comparison marks the first destination block of the uninterrupted mixed run leading to the first minimizing cut followed by a joint non-increase. Along with `ratio` (75% depth rounded half up), it is reported for comparison only.

## From hidden states to a decision

At the selected depth, average the difference of class means across languages with equal weights for the three topics. This gives one shared direction $w$. For language $a$, let $\mu_a$ be its topic-balanced mean state. Predict the affirmative label when $w^\top(h_k-\mu_a)>0$. This score has no probability interpretation. The exported runtime retains the embedding, the first $k$ blocks and one readout. No output vocabulary projection is needed for this binary task.

## Interpretation

The method assumes a single trend change. Sign tests can respond to tiny fluctuations, and resampling the same calibration groups cannot quantify uncertainty on other topics. A stable cut may precede a usable decision signal. For example, the Gemma 3 1B IT run chose block 13 with 100% endpoint support, yet accuracy on the earlier five-task panel was 50.00% at block 13 and 57.20% at block 14. The selector offers a reproducible cut for comparison. The mechanism or location of language-specific computation remains an open question.
