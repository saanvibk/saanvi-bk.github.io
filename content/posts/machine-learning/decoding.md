---
title: "Decoding Strategies: From Logits to a Generated Answer"
date: 2026-11-25
draft: false
tags: ["Machine Learning", "LLMs", "Transformers", "Inference", "Decoding"]
categories: ["Machine Learning"]
---

# Decoding Strategies: From Logits to a Generated Answer

In the previous KV-cache article, I explored how autoregressive generation works more efficiently using cached keys and values. We prefill the prompt, store the keys and values from each Transformer layer, and then process only the newest token at every decoding step.

But there is one important part we haven't explored yet.

After the final Transformer layer and the language model head, the model produces one logit for every token in its vocabulary.

So, how does it decide which token should actually be added to the generated answer?

This is where **decoding** comes in.

Decoding is not another Transformer layer. It doesn't retrain the model or modify its weights. It is an algorithm that operates on the output of the model and decides which token to select.

The generation loop looks like this:

```text
prefix → model + KV cache → next-token logits → decoding rule → chosen token
  ↑                                                              |
  └──────────────── append the token ────────────────────────────┘
```

The model gives us a distribution over possible next tokens. The decoding strategy decides how to use that distribution.

There are several ways to do this:

- Greedy decoding always chooses the highest-scoring token.
- Sampling selects a token according to its probability.
- Temperature controls how sharp or flat the probability distribution is.
- Top-k and top-p remove less likely candidates from the distribution.
- Beam search keeps multiple possible continuations instead of committing to just one.

Let's understand these strategies using a small example.

---

## 1. Where Decoding Sits in the Generation Loop

Suppose we give an LLM this prompt:

```text
the cat sat on the
```

The model processes the prompt, and the final hidden state passes through the language model head.

The language model head produces logits for every token in the vocabulary.

To make the calculations easier to understand, let's assume our vocabulary contains only six possible tokens.

The model produces the following logits:

| Candidate token | Logit ($z_i$) |
|---|---:|
| `mat` | 3 |
| `rug` | 2 |
| `floor` | 1 |
| `sofa` | 0 |
| `quantum` | -1 |
| `banana` | -2 |

One important thing to understand here is that **logits are not probabilities**.

They are raw scores produced by the model. They can be positive, negative, or zero, and they are not restricted to the range of 0 to 1.

A higher logit indicates a stronger preference relative to the other candidates.

We can convert these logits into probabilities using softmax.

The softmax formula is:

$$
P(i) = \frac{e^{z_i}}{\sum_j e^{z_j}}
$$

Where:

- $z_i$ is the logit of a particular token.
- $e^{z_i}$ is the exponentiated logit.
- The denominator is the sum of exponentiated logits for all tokens.
- $P(i)$ is the resulting probability of that token.

After applying softmax, we get:

| Candidate token | Probability |
|---|---:|
| `mat` | 0.6337 |
| `rug` | 0.2331 |
| `floor` | 0.0858 |
| `sofa` | 0.0316 |
| `quantum` | 0.0116 |
| `banana` | 0.0043 |

The probabilities add up to approximately 1.

So, given the prompt `the cat sat on the`, the model assigns the highest probability to `mat`.

But this doesn't mean the model must always select `mat`.

Decoding has two separate jobs:

1. Optionally modify or filter the probability distribution.
2. Choose one token using a deterministic or random selection rule.

Once a token is selected, it is appended to the existing sequence. The model then produces a new distribution for the next token, and the process repeats.

The complete process looks like this:

```mermaid
flowchart LR
    P["Prefix + KV cache"] --> M["Transformer + LM head"]
    M --> Z["Next-token logits"]
    Z --> T["Temperature"]
    T --> S["Softmax"]
    S --> F["Top-k / Top-p filtering"]
    F --> R["Renormalize"]
    R --> C["Argmax or sampling"]
    C --> A["Append token"]
    A --> P
```

An important detail: the decoding algorithm only needs the final logits. It doesn't need to inspect attention weights, residual streams, or the cached keys and values.

The Transformer performs the expensive computation. Decoding handles the final token-selection decision.

---

## 2. Greedy Decoding Versus Sampling

There are two basic ways to select the next token: greedy decoding and sampling.

### Greedy Decoding: Always Take the Argmax

Greedy decoding is the simplest approach.

It always selects the token with the highest logit.

Mathematically:

$$
x_t = \arg\max_i z_i
$$

Here:

- $x_t$ is the token selected at the current generation step.
- $z_i$ is the logit of candidate token $i$.
- $\arg\max$ returns the index of the highest-scoring candidate.

In our example, the logits are:

```text
mat      → 3
rug      → 2
floor    → 1
sofa     → 0
quantum  → -1
banana   → -2
```

Since `mat` has the highest score, greedy decoding selects it.

The generated text becomes:

```text
the cat sat on the mat
```

The model then processes the updated sequence and predicts the next token.

Given the same model, prompt, numerical implementation, and stopping conditions, greedy decoding produces the same answer every time.

This makes it useful when we want reproducible outputs or when the most likely continuation is appropriate.

However, greedy decoding has two limitations:

**1. Repeated answers**

As greedy always selects the highest-scoring token, asking the same question again with the same conditions produces the same output.

Sometimes this is exactly what we want, but it can become limiting when we want different possible responses.

**2. Locally optimal choices**

The token with the highest probability at the current step does not necessarily lead to the highest-probability complete answer.

This is a more interesting limitation, and we will understand it later when we discuss beam search.

### Sampling: Draw According to the Probabilities

Instead of always selecting the highest-probability token, we can randomly select a token according to the probability distribution.

This is called sampling.

The mathematical representation is:

$$
x_t \sim \operatorname{Categorical}(p_1, p_2, \ldots, p_V)
$$

Here:

- $x_t$ is the selected token.
- $p_i$ is the probability of candidate token $i$.
- $V$ is the vocabulary size.
- Categorical represents a probability distribution over a set of possible choices.

Using our example:

| Token | Probability |
|---|---:|
| `mat` | 63.37% |
| `rug` | 23.31% |
| `floor` | 8.58% |
| `sofa` | 3.16% |
| `quantum` | 1.16% |
| `banana` | 0.43% |

If we independently sample 100 times from this same distribution, we would expect approximately:

- 63 selections of `mat`
- 23 selections of `rug`
- 9 selections of `floor`
- 3 selections of `sofa`
- 1 selection of `quantum`
- Less than 1 selection of `banana`

These are expected frequencies, not guaranteed results.

Unlike greedy decoding, sampling doesn't always choose the most probable token. Even `banana` has a small chance of being selected.

This is useful because it allows different valid responses across multiple runs.

However, sampling also introduces some risks:

- Different runs can produce different answers.
- A low-probability mistake can still be selected.
- Once a token is selected, it becomes part of the context for the next generation step.

For example, if sampling selects `rug` instead of `mat`, the next prediction is based on:

```text
the cat sat on the rug
```

The next forward pass therefore conditions on a different sequence.

This means randomness can influence the entire continuation. Both diversity and errors can compound as generation continues.

A random number generator is used to make the selection. Fixing its seed makes a particular sampling run reproducible, but it doesn't turn sampling into greedy decoding.

---

## 3. Temperature: Reshape the Whole Distribution

So far, we have seen that the model produces a probability distribution and sampling selects from it.

But what if we want to control how strongly the model prefers the highest-probability tokens?

This is where **temperature** comes in.

Temperature is applied to logits before softmax.

The formula is:

$$
p_i(T) =
\frac{e^{z_i/T}}
{\sum_j e^{z_j/T}},
\qquad T > 0
$$

Where:

- $z_i$ is the original logit.
- $T$ is the temperature.
- $p_i(T)$ is the probability after temperature scaling and softmax.

Temperature changes the gaps between logits before exponentiation.

There are three important cases:

- $T < 1$: enlarges the logit gaps and makes the distribution sharper.
- $T = 1$: leaves the original softmax distribution unchanged.
- $T > 1$: shrinks the logit gaps and makes the distribution flatter.

Let's see this using our six-token example.

The original logits are:

```text
[3, 2, 1, 0, -1, -2]
```

### Temperature = 0.5

First, divide every logit by 0.5:

$$
[3,2,1,0,-1,-2] / 0.5
$$

$$
= [6,4,2,0,-2,-4]
$$

Then apply softmax.

The resulting probability distribution becomes:

| Token | Probability at T = 0.5 |
|---|---:|
| `mat` | 0.8647 |
| `rug` | 0.1170 |
| `floor` | 0.0158 |
| `sofa` | 0.0021 |
| `quantum` | 0.0003 |
| `banana` | 0.00004 |

Notice how `mat` now has approximately 86.47% probability instead of 63.37%.

The distribution has become sharper, and the highest-scoring token dominates.

### Temperature = 1

At temperature 1, nothing changes. We get the original softmax distribution.

### Temperature = 2

Now divide the original logits by 2:

$$
[3,2,1,0,-1,-2] / 2
$$

$$
= [1.5,1,0.5,0,-0.5,-1]
$$

After applying softmax, the distribution becomes:

| Token | T = 0.5 | T = 1 | T = 2 |
|---|---:|---:|---:|
| `mat` | 0.8647 | 0.6337 | 0.4141 |
| `rug` | 0.1170 | 0.2331 | 0.2512 |
| `floor` | 0.0158 | 0.0858 | 0.1523 |
| `sofa` | 0.0021 | 0.0316 | 0.0924 |
| `quantum` | 0.0003 | 0.0116 | 0.0560 |
| `banana` | 0.00004 | 0.0043 | 0.0340 |

At higher temperature, lower-ranked tokens receive a larger share of the probability distribution.

This is why temperature is often described as a creativity setting.

However, the actual mechanism is more precise: it controls how often lower-ranked tokens are sampled. Whether that produces creativity, diversity, incoherence, or incorrect answers depends on what the model has assigned probabilities to in the first place.

### Three Important Details About Temperature

**1. Temperature does not change the token ordering.**

For any positive temperature, dividing all logits by the same positive number preserves their ordering.

`mat` remains the highest-scoring token.

Therefore, temperature doesn't meaningfully change greedy decoding.

**2. Temperature is applied before softmax.**

It scales the logits before converting them into probabilities. It is not applied to already-calculated probabilities.

**3. Temperature = 0 is not literal division by zero.**

APIs that offer temperature 0 generally interpret it as greedy decoding rather than performing a mathematical division by zero.

One more important point: temperature alone doesn't remove low-probability tokens.

At any finite positive temperature, every token with a finite logit still has a nonzero probability.

If we want to completely remove some candidates, we need filtering techniques such as top-k or top-p.

---

## 4. Top-k Sampling: Keep a Fixed Shortlist

Temperature changes the shape of the probability distribution, but it doesn't remove any tokens completely.

Top-k sampling solves a different problem.

Instead of allowing every token to participate in sampling, top-k keeps only the $k$ highest-probability tokens.

The remaining tokens are assigned a probability of zero.

Let's use our original probability distribution:

| Token | Probability |
|---|---:|
| `mat` | 0.6337 |
| `rug` | 0.2331 |
| `floor` | 0.0858 |
| `sofa` | 0.0316 |
| `quantum` | 0.0116 |
| `banana` | 0.0043 |

Suppose we choose:

$$
k = 3
$$

This means we retain only the three highest-probability tokens:

```text
mat, rug, floor
```

Everything else is removed.

### Step 1: Calculate the Remaining Probability Mass

The original probabilities of the three surviving tokens add up to:

$$
0.6337 + 0.2331 + 0.0858 = 0.9526
$$

The remaining probability is 0.9526, not 1.

We cannot directly sample from these values because a valid categorical probability distribution must sum to 1.

### Step 2: Renormalize the Probabilities

To fix this, divide each surviving probability by the total probability mass of the surviving tokens.

The formula is:

$$
P_{\text{new}}(i) =
\frac{P(i)}
{\sum_{j \in \text{survivors}}P(j)}
$$

For `mat`:

$$
P(\text{mat}) = \frac{0.6337}{0.9526}
\approx 0.6652
$$

For `rug`:

$$
P(\text{rug}) = \frac{0.2331}{0.9526}
\approx 0.2447
$$

For `floor`:

$$
P(\text{floor}) = \frac{0.0858}{0.9526}
\approx 0.0900
$$

The final distribution becomes:

| Token | Top-3 probability |
|---|---:|
| `mat` | 0.6652 |
| `rug` | 0.2447 |
| `floor` | 0.0900 |

Everything else has probability exactly zero.

Now sampling chooses among these three remaining tokens.

Renormalization is important because it restores the total probability to 1 without changing the relative odds between the surviving tokens.

### Two Extreme Cases

Top-k also connects back to the earlier decoding strategies:

- $k = 1$: only the highest-probability token remains, so sampling becomes greedy.
- $k = V$: the entire vocabulary is retained, so top-k adds no filtering.

Here, $V$ represents the vocabulary size.

### Why Can Fixed Top-k Be a Problem?

A fixed shortlist doesn't adapt to how uncertain the model is.

Consider two situations.

**Case 1: A confident distribution**

```text
0.97, 0.01, 0.005, 0.005, ...
```

Here, the model strongly prefers one token. Keeping 10 tokens might introduce several unlikely alternatives.

**Case 2: An uncertain distribution**

```text
0.24, 0.22, 0.20, 0.18, 0.16
```

Here, several tokens have similar probabilities. Keeping only three would remove multiple plausible choices.

The same value of $k$ cannot be ideal for both situations.

This is the motivation behind top-p sampling.

---

## 5. Top-p Sampling: Keep Enough Tokens to Cover a Probability Mass

Top-p sampling is also called **nucleus sampling**.

Unlike top-k, which keeps a fixed number of tokens, top-p keeps enough of the highest-probability tokens to reach a specified cumulative probability.

The idea is to select the smallest set of tokens whose cumulative probability is at least $p$.

Let's return to our original distribution:

| Token | Probability | Cumulative probability |
|---|---:|---:|
| `mat` | 0.6337 | 0.6337 |
| `rug` | 0.2331 | 0.8668 |
| `floor` | 0.0858 | 0.9526 |
| `sofa` | 0.0316 | 0.9841 |
| `quantum` | 0.0116 | 0.9958 |
| `banana` | 0.0043 | 1.0000 |

The cumulative probability is calculated by adding probabilities from the highest to the lowest.

Now let's try different values of $p$.

### Case 1: p = 0.50

The first token, `mat`, already has a probability of 0.6337.

Since:

$$
0.6337 \geq 0.50
$$

Only `mat` survives.

### Case 2: p = 0.90

First:

$$
P(\text{mat}) = 0.6337
$$

Then:

$$
P(\text{mat}) + P(\text{rug}) = 0.8668
$$

This is still below 0.90.

After including `floor`:

$$
0.6337 + 0.2331 + 0.0858 = 0.9526
$$

Now the threshold is reached.

The surviving tokens are:

```text
mat, rug, floor
```

### Case 3: p = 0.96

The first three tokens have a cumulative probability of 0.9526, which is still below 0.96.

So we include `sofa`:

$$
0.9526 + 0.0316 = 0.9842
$$

The surviving tokens are now:

```text
mat, rug, floor, sofa
```

The token that crosses the threshold is included. Otherwise, the retained probability mass would remain below the requested threshold.

### Top-k vs Top-p

This is the main difference:

```text
Top-k: Fixed NUMBER of candidates, variable probability mass.

Top-p: Fixed probability MASS, variable number of candidates.
```

At one generation step, the top-p nucleus might contain only one token.

At another step, it could contain hundreds of tokens.

The number of surviving candidates adapts to the shape of the model's probability distribution.

A high setting such as $p = 1$ performs no truncation. A smaller setting removes more of the probability tail.

However, a smaller value isn't automatically better. A very aggressive cutoff can remove valid alternatives, while a generous cutoff can allow unlikely candidates to remain.

### Top-k and Top-p Do Not Change What the Model Has Learned

There is an important distinction here.

Top-k and top-p only modify the distribution used by the sampler.

They do not:

- Rerun the Transformer.
- Change the model's logits.
- Update model weights.
- Teach the model that removed tokens are incorrect.

At the next generation position, the model produces a new distribution over the entire vocabulary, and filtering is applied again.

This also means that a token removed at one step is not permanently banned from the next step.

The exclusion only applies to the current token-selection decision.

---

## 6. The Complete Local Sampler, in Plain NumPy

Now that we understand the individual techniques, we can combine them into a small sampler.

The function below:

1. Applies temperature scaling.
2. Converts logits into probabilities using softmax.
3. Optionally applies top-k filtering.
4. Optionally applies top-p filtering.
5. Renormalizes the remaining probabilities.
6. Samples a token.

Temperature 0 is treated as greedy decoding.

```python
import numpy as np


def softmax(z):
    z = z - z.max()                         # numerical stability
    e = np.exp(z)
    return e / e.sum()


def choose_next(logits, rng, temperature=1.0, k=None, p=None):
    if temperature == 0:
        return int(logits.argmax())

    probs = softmax(logits / temperature)
    order = np.argsort(-probs)              # descending probability
    keep = np.ones(len(probs), dtype=bool)

    if k is not None:
        keep[order[k:]] = False

    if p is not None:
        cumulative = np.cumsum(probs[order])
        cutoff = min(np.searchsorted(cumulative, p) + 1, len(probs))
        keep[order[cutoff:]] = False        # include the token crossing p

    probs[~keep] = 0.0
    probs /= probs.sum()

    return int(rng.choice(len(probs), p=probs))
```

Let's understand some important parts.

### The Softmax Function

```python
def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()
```

The first line subtracts the maximum logit from every logit.

This is done for numerical stability.

It prevents unnecessarily large exponentials, which can cause numerical overflow.

Subtracting the same value from all logits doesn't change the resulting softmax probabilities.

### Temperature

```python
probs = softmax(logits / temperature)
```

This divides the logits by the temperature before applying softmax.

A lower temperature creates a sharper distribution, while a higher temperature creates a flatter one.

### Sorting the Probabilities

```python
order = np.argsort(-probs)
```

This sorts token indices from highest probability to lowest.

The negative sign makes the ordering descending.

### Top-k Filtering

```python
if k is not None:
    keep[order[k:]] = False
```

This removes all candidates after the first $k$ tokens.

### Top-p Filtering

```python
if p is not None:
    cumulative = np.cumsum(probs[order])
    cutoff = min(np.searchsorted(cumulative, p) + 1, len(probs))
    keep[order[cutoff:]] = False
```

Here:

- `np.cumsum()` calculates cumulative probabilities.
- `np.searchsorted()` finds where the cumulative probability reaches the requested threshold.
- `+1` ensures that the token crossing the threshold is included.
- The remaining candidates are removed.

### Renormalization and Sampling

```python
probs[~keep] = 0.0
probs /= probs.sum()

return int(rng.choice(len(probs), p=probs))
```

The removed tokens receive probability zero.

The remaining probabilities are normalized again, and `rng.choice()` selects a token according to the resulting distribution.

For our six-token example:

- `choose_next(..., k=3)` samples from the three-token distribution in the top-k example.
- With `p=0.90`, the same three tokens survive.
- With `p=0.50`, only `mat` survives.

Real libraries may offer additional logits processors and can define a particular order for applying multiple filters.

The order matters because temperature changes cumulative probability mass, and combining top-k with top-p can result in a smaller candidate set than either filter alone.

The overall pipeline is:

```text
logits
   ↓
divide by temperature
   ↓
stable softmax
   ↓
optional truncation
   ↓
renormalize surviving probabilities
   ↓
sample
```

During actual generation, the returned token ID is appended to the sequence.

With cached decoding, that token becomes the only new input at the next step.

The sampler itself doesn't need the KV cache. The Transformer does.

---

## 7. Why Greedy Can Miss the Best Sequence

So far, we have looked at how to select one token from the current probability distribution.

Greedy decoding commits to the highest-probability token immediately.

Top-k and top-p change which candidates are available for sampling, but they don't solve the problem of committing to one path.

Let's understand why.

Suppose we have two possible two-token continuations.

```text
Path A:
First token A1 has probability = 0.60
Second token A2 has probability = 0.50

Path B:
First token B1 has probability = 0.40
Second token B2 has probability = 0.90
```

Greedy decoding chooses A1 because:

$$
0.60 > 0.40
$$

But let's calculate the probability of each complete sequence.

For Path A:

$$
P(A) = 0.60 \times 0.50
$$

$$
P(A) = 0.30
$$

For Path B:

$$
P(B) = 0.40 \times 0.90
$$

$$
P(B) = 0.36
$$

So we get:

| Sequence | Probability |
|---|---:|
| Path A | 0.30 |
| Path B | 0.36 |

Greedy chooses Path A because its first token has the higher probability.

However, Path B has the higher probability as a complete sequence.

This shows that selecting the highest-probability token at each step doesn't necessarily produce the most probable complete sequence.

The issue is that greedy decoding makes locally optimal decisions.

The probability of a complete sequence is calculated by multiplying the conditional probabilities of its individual tokens:

$$
P(x_1,\ldots,x_T \mid \text{prompt})
=
\prod_{t=1}^{T}
P(x_t \mid \text{prompt},x_1,\ldots,x_{t-1})
$$

Maximizing every individual factor separately doesn't necessarily maximize the entire product.

In practice, we often compare sums of log-probabilities instead of multiplying many small probabilities.

This is because products of small numbers can become extremely small.

Taking logarithms gives:

$$
\log P(x_1,\ldots,x_T \mid \text{prompt})
=
\sum_{t=1}^{T}
\log P(x_t \mid \text{prompt},x_1,\ldots,x_{t-1})
$$

The objective is the same, but the sum is numerically easier to manage.

This is the problem that beam search attempts to address.

---

## 8. Beam Search: Keep Several Partial Answers

Instead of immediately committing to one token, what if we keep multiple possible sequences and explore how they develop?

This is the idea behind **beam search**.

Beam search maintains the best $B$ partial sequences at every generation step.

Here, $B$ is called the beam width.

Let's use our previous example with:

$$
B = 2
$$

### Step 1: Keep Two Candidates

Instead of keeping only A1, we keep both:

```text
A1 → 0.60
B1 → 0.40
```

### Step 2: Expand Both Candidates

Now we expand both sequences:

```text
A1 → A2 = 0.60 × 0.50 = 0.30

B1 → B2 = 0.40 × 0.90 = 0.36
```

The complete partial sequences now have these scores:

| Sequence | Probability |
|---|---:|
| A1 → A2 | 0.30 |
| B1 → B2 | 0.36 |

If these are the only candidates, beam search retains B1 → B2.

This is the sequence that greedy decoding missed.

### How Beam Search Works

The algorithm can be understood through these steps:

1. Start with one empty or prompt-only beam.
2. Run the model for every active beam and obtain its next-token log-probabilities.
3. Expand each beam using possible next tokens.
4. Calculate the score of each expanded sequence.
5. Retain the best $B$ sequences.
6. Repeat until the stopping conditions are met.
7. Choose among the completed sequences.

The important difference is that beam search keeps multiple sequence hypotheses instead of selecting only one token at every step.

### Beam Search Is Not the Same as Top-k Sampling

Both methods involve keeping multiple candidates, but they operate differently.

| Top-k sampling | Beam search |
|---|---|
| Selects a shortlist of tokens from one distribution. | Maintains multiple partial sequences. |
| Samples one token from the shortlist. | Expands several candidate sequences. |
| Works at the current token-selection step. | Searches across multiple generation steps. |
| Filters candidates using individual token probabilities. | Ranks sequences using accumulated sequence scores. |

Top-k is a filtering technique.

Beam search is a sequence-search algorithm.

### The Cost: Multiple Sequences, Multiple Cache States

Beam search can be more expensive than greedy decoding.

If the beam width is $B$, the active forward-pass and KV-cache work grows roughly in proportion to $B$, apart from batching and implementation optimizations.

Each beam has a different generated prefix.

Because of this, each beam needs its own logical KV-cache state.

There is also an important implementation detail.

When beams are removed or reordered, their cached keys and values must also be removed or reordered accordingly.

Otherwise, the visible token sequence could become inconsistent with its cached attention information.

For example, a surviving text prefix might accidentally use the cached keys and values belonging to another candidate sequence.

This is a classic beam-search implementation bug.

### Two Practical Qualifications

**1. Raw log-probability can favor shorter answers.**

Every generated token adds a non-positive log-probability.

Because of this, stopping early can sometimes appear more attractive when we compare raw sequence scores.

Length normalization is one way to reduce this bias.

A common approach is dividing the sequence score by a length term:

$$
\text{Normalized Score}
=
\frac{\text{Sequence Score}}{T^\alpha}
$$

Where:

- $T$ is the sequence length.
- $\alpha$ controls the length-normalization effect.

This is used in tasks such as machine translation.

**2. Highest probability doesn't always mean the best human-readable answer.**

Beam search can produce generic, repetitive, or bland text.

A high model probability doesn't automatically mean that an answer is interesting or useful.

Beam search remains useful for more constrained conditional-generation tasks, while open-ended chat commonly uses greedy or sampled decoding rather than large beam searches.

---

## 9. Choosing a Strategy, and Knowing What It Cannot Fix

There isn't one universally best decoding strategy.

Each strategy makes a different trade-off between determinism, diversity, sequence-level search, and computational cost.

Here's a comparison:

| Strategy | What it changes | Main strength | Main risk or cost |
|---|---|---|---|
| Greedy | Chooses argmax at every step | Deterministic and inexpensive | Local decisions and repetitive answers |
| Temperature sampling | Changes distribution sharpness | Adjustable diversity | High temperature can introduce unlikely tokens |
| Top-k | Fixed number of candidates | Simple removal of the probability tail | Doesn't adapt to uncertainty |
| Top-p | Adaptive candidate set | Adapts to cumulative probability mass | Can still retain or remove unsuitable alternatives |
| Beam search | Number of retained prefixes | Better sequence-level search | More computation and cache usage; may favor generic text |

A reasonable starting point is:

- Use greedy decoding when reproducibility and a single most-likely answer matter.
- Use moderate sampling with truncation when several valid phrasings are desirable.
- Use beam search when sequence-level probability is a useful measure of output quality and the extra search cost is justified.

These are starting points, not universal rules. The right strategy should be evaluated against the task.

### What Decoding Cannot Fix

Decoding can change how the model uses its existing probability distribution, but it cannot fix every problem.

**1. It cannot add missing knowledge.**

If the correct answer has negligible probability, truncation won't make the model know it.

**2. It cannot guarantee factual correctness.**

A confidently generated false statement is still false.

**3. It cannot change the training distribution.**

Decoding only manipulates the model's existing output distribution during inference.

**4. It cannot completely eliminate repetition.**

Even under greedy decoding, low temperature, or narrow truncation, high-probability repetitive patterns can still occur.

**5. It cannot make different runs directly comparable without controls.**

When evaluating generated text, we need to control factors such as:

- Prompt
- Model version
- Random seed
- Stopping rule
- Filtering settings

There are also other techniques, such as repetition penalties, frequency penalties, and presence penalties.

These are additional logits processors that modify token scores based on tokens already generated. They are separate from temperature, top-k, and top-p.

Stopping rules are separate too.

For example:

- `<EOS>` token
- Maximum number of new tokens
- Stop strings
- Tool-call completion conditions

These determine when generation ends, rather than which probability distribution produced the last token.

---

## 10. Summary

After exploring all these techniques, here are the main things I took away:

- A Transformer produces next-token logits. Decoding converts those logits into a chosen token, appends it to the sequence, and repeats. KV caching makes the forward pass more efficient but doesn't change the token-selection decision.
- Greedy decoding selects the highest-scoring token using argmax. Ancestral sampling selects according to token probabilities and can produce different outputs across runs.
- Temperature divides logits before softmax. Lower temperatures sharpen the distribution, while higher temperatures flatten it. Temperature doesn't change the argmax and isn't a literal operation at $T=0$.
- Top-k keeps a fixed number of candidates, while top-p keeps the smallest set of candidates covering a specified cumulative probability mass. Both remove the remaining candidates and renormalize the probabilities.
- Filtering happens independently at every generation step. It doesn't update model weights or permanently ban tokens.
- The highest-probability token at one step doesn't necessarily lead to the most probable complete sequence. Beam search addresses this by keeping multiple partial sequences and ranking them using accumulated log-probabilities.
- Beam search requires a consistent KV-cache state for every active hypothesis and can increase computation and memory usage roughly with beam width.
- Decoding can reshape and search the probability distribution the model already produces. It cannot guarantee factual correctness, add missing knowledge, or replace proper evaluation.

---

## 11. Exercises — Reasoning Only

These exercises are meant to help connect the formulas and concepts rather than just memorize their definitions.

1. In the six-token example, which tokens survive top-p with $p=0.85$? What about $p=0.95$? Explain why the answer changes between those thresholds.

2. After top-3 filtering, `mat` increases from probability 0.6337 to 0.6652. Did the model become more confident in `mat`? What exactly changed?

3. Why does temperature leave greedy decoding unchanged at every finite positive $T$, even though it changes ancestral sampling?

4. A distribution is:

   $$
   (0.50, 0.20, 0.15, 0.10, 0.05)
   $$

   Compute the top-2 renormalized distribution and the top-p nucleus at $p=0.80$.

5. Why can top-k = 5 be too permissive at one generation step and too restrictive at another? Use the shape of the distribution in your answer.

6. Greedy picks a token with probability 0.7, after which the best continuation has probability 0.2. Another first token has probability 0.3, followed by a token with probability 0.9. Compare the two sequence probabilities and explain greedy's mistake.

7. A beam-search implementation keeps the correct text prefixes but produces nonsense after the first pruning step. Its KV cache was not reordered when the beams were pruned. Explain the mismatch.

8. Why would setting top-p to 0.5 at one step not permanently restrict the model to its top 50% probability mass for the entire answer?

9. A user raises temperature from 0.7 to 1.4 to make a factual question-answering system more accurate. Explain why this is aiming the knob at the wrong problem.

10. Beam width 4 and top-k = 4 both contain the number 4. Describe what each number limits and why the algorithms are not interchangeable.

---

## 12. What Comes Next?

Decoding strategies help us decide which token to accept at each generation step.

But this brings up another interesting question:

Can we avoid running the full model separately for every accepted token without changing the resulting output distribution?

This leads to **speculative decoding**.

The basic idea is to use a smaller, cheaper draft model to propose several tokens. A larger target model then verifies those proposed tokens in parallel.

The process connects the serial generation loop we explored in the KV-cache article with a specific acceptance rule designed to preserve the target model's output distribution.

This is another interesting part of making LLM inference faster and more efficient.

For now, the important thing is understanding that generating text involves more than predicting the next token. There are several decisions and algorithms around the Transformer that determine how the final answer is produced.
