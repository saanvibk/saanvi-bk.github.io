---
title: "From Text to Vector Embeddings: A Beginner's Guide"
date: 2026-09-27
draft: false
---

When people first hear about **embeddings**, the explanation can feel mysterious:

> Text goes into a model, and a vector comes out.

What happens in between?

This post follows one sentence all the way through that process:

```text
Alice likes machine learning.
```

The goal is not to memorize one model's exact implementation. Different embedding models use different tokenizers, Transformer architectures, pooling methods, and projection layers. Instead, we will build a useful mental model of the common pipeline and connect it to semantic search and RAG.

## The complete pipeline

At a high level, the process looks like this:

```text
Text
  ↓
Tokenizer
  ↓
Token IDs
  ↓
Token embeddings
  ↓
Positional information
  ↓
Transformer layers
  ↓
Contextual token representations
  ↓
Pooling / projection / normalization
  ↓
One final text embedding
```

The final result is a list of numbers, such as a 384-dimensional or 768-dimensional vector. Those numbers are not a human-readable summary. They are a location in a learned mathematical space where texts with related meanings can be close to one another.

## 1. Text is converted into tokens

Our starting point is ordinary text:

```text
Alice likes machine learning.
```

A neural network does not receive this sentence as a string. It receives numbers. The first step is therefore **tokenization**, which means breaking text into pieces called tokens.

A tokenizer might split this sentence into words and punctuation:

```text
["Alice", "likes", "machine", "learning", "."]
```

However, modern tokenizers often use **subword tokenization**. A rare or long word might be divided into smaller pieces:

```text
"unbelievable" → ["un", "believ", "able"]
```

Subwords let the model handle words it has not seen as complete vocabulary items. It can combine familiar pieces instead of requiring a separate vocabulary entry for every possible word.

### Tokens become IDs

The tokenizer has a vocabulary: a mapping from each known token to an integer ID. For example, the mapping could look like this:

```text
Alice      → 1523
likes      → 843
machine    → 9214
learning   → 3672
.          → 13
```

The model then receives:

```text
[1523, 843, 9214, 3672, 13]
```

These numbers are only labels. Token ID `1523` does not mean that `Alice` is mathematically larger or more important than a token with ID `843`. The IDs are used to look up learned vectors in the next step.

Some models also add special tokens, such as a start token, end token, or `[CLS]` token. The exact special tokens depend on the model and tokenizer.

## 2. Token IDs become token embeddings

An integer ID is not yet useful as a rich input to a neural network. The model uses an **embedding matrix** to turn every ID into a vector.

Suppose the model has a vocabulary of 30,000 tokens and uses vectors with 768 numbers. Its embedding matrix has shape:

```text
30,000 × 768
```

Each row belongs to one token. Looking up the row for each token ID might give us something like:

```text
Alice      → [0.21, -0.34, 0.17, ..., 0.42]
likes      → [0.11,  0.52, 0.08, ..., 0.19]
machine    → [0.72, -0.14, 0.31, ..., 0.08]
learning   → [0.63,  0.27, 0.44, ..., 0.91]
```

These values are learned during training. They are not manually assigned definitions of the words. Training gradually adjusts them so that the model can perform its task well.

At this point, the sentence can be represented as a matrix:

```text
5 tokens × 768 numbers per token
```

This is called a **sequence of token embeddings**. It is important not to confuse it with the final sentence embedding. We are still inside the model, and we still have one vector per token.

## 3. The model needs token positions

Consider these two sentences:

```text
Alice likes machine learning.
Machine learning likes Alice.
```

They contain mostly the same tokens, but the order is different. Order changes meaning, so the model needs some way to know where each token occurs:

```text
Alice      → position 0
likes      → position 1
machine    → position 2
learning   → position 3
.          → position 4
```

This is the role of **positional information**. Depending on the architecture, a model may use learned positional embeddings, sinusoidal encodings, rotary positional embeddings (RoPE), or another method.

The important idea is not that every model adds the same type of position vector. It is that the model must receive information that lets it distinguish:

```text
Alice likes machine learning
```

from:

```text
Machine learning likes Alice
```

After token information and positional information are combined, the representations are ready for the Transformer.

## 4. Transformer layers add context

A Transformer encoder processes all token representations through a stack of layers:

```text
Token + position representations
              ↓
        Transformer layer 1
              ↓
        Transformer layer 2
              ↓
              ...
              ↓
        Transformer layer N
```

A typical Transformer layer contains self-attention, a feed-forward network, residual connections, and layer normalization. The exact ordering varies between architectures, but each part has a useful role.

### Self-attention: tokens look at other tokens

Before self-attention, the vector for `likes` is primarily associated with that token. But to understand the sentence, the model should connect `likes` with its subject and object:

```text
Who likes something?
→ Alice

What does Alice like?
→ machine learning
```

**Self-attention** allows each token to gather information from other tokens in the same sequence. It produces a new representation for each token that is influenced by the surrounding context.

For example, after attention, the representation for `learning` is not just a general representation of the word `learning`. It can also reflect that it appears after `machine`, making the phrase `machine learning` meaningful.

### Query, key, and value

Self-attention creates three versions of the input matrix, usually called the **query**, **key**, and **value** matrices:

$$
Q = XW_Q
$$

$$
K = XW_K
$$

$$
V = XW_V
$$

Here:

* `X` is the current sequence of token representations.
* `W_Q`, `W_K`, and `W_V` are learned weight matrices.
* `Q`, `K`, and `V` are different learned views of the same input.

A helpful intuition is:

* A **query** represents what a token is looking for.
* A **key** represents what a token can offer for matching.
* A **value** is the information that will be passed along when a match is useful.

The model compares queries with keys to calculate attention scores:

$$
Attention(Q,K,V) = softmax\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

The dot product `QKᵀ` measures how well queries and keys match. Dividing by `√dₖ` keeps the scores at a manageable scale, and `softmax` converts them into weights that sum to one. The weighted values are then combined to create updated token representations.

The words “query,” “key,” and “value” are an analogy for their mathematical roles. The model is not literally asking English questions internally.

### Feed-forward network

After attention, each token representation is passed through a small neural network, often called the **feed-forward network**:

```text
Representation
      ↓
Linear transformation
      ↓
Nonlinear activation
      ↓
Linear transformation
      ↓
Updated representation
```

A simplified equation is:

$$
FFN(x) = W_2\sigma(W_1x+b_1)+b_2
$$

The attention sublayer mainly mixes information between token positions. The feed-forward sublayer then transforms the information at each position using learned weights and a nonlinear activation such as GELU.

### Residual connections and normalization

Transformer layers also use **residual connections**, sometimes called skip connections. Instead of throwing away the original input, a sublayer can add its update to it:

```text
new representation = original representation + learned update
```

This helps information and gradients move through many layers. **Layer normalization** keeps activations well-behaved and helps make training more stable. The exact placement of normalization differs between models, so these components should be understood by their purpose rather than by one fixed diagram.

## 5. Contextual representations come out of the Transformer

After the final Transformer layer, we still have one vector for each token:

```text
Alice      → [768 numbers]
likes      → [768 numbers]
machine    → [768 numbers]
learning   → [768 numbers]
.          → [768 numbers]
```

The difference is that these vectors are now **contextual**. The representation for a token depends on the other tokens around it.

This is why the same token can be represented differently in different sentences. For example, `bank` in “I sat beside the river bank” should be understood differently from `bank` in “I deposited money at the bank.” The surrounding tokens help the model distinguish those contexts.

## 6. Token vectors become one text vector

For semantic search or RAG, we usually want one vector for a whole sentence or document chunk, not a separate vector for every token. The model therefore needs a final aggregation step.

### Mean pooling

One common method is **mean pooling**: average the token vectors element by element.

For three small vectors:

```text
A = [1, 2, 3]
B = [2, 4, 6]
C = [3, 6, 9]
```

mean pooling gives:

$$
\frac{A+B+C}{3} = [2,4,6]
$$

With a real model, averaging five 768-dimensional token vectors produces one 768-dimensional vector. When padding tokens are present, a correct implementation uses an attention mask so that padding does not affect the average.

### A special `[CLS]` representation

Some BERT-style models add a special `[CLS]` token at the beginning:

```text
[CLS] Alice likes machine learning .
```

The model can use the final representation of `[CLS]` as a summary of the sequence. This can work well when the model was trained for that purpose.

However, taking `[CLS]` from any Transformer does not automatically produce a high-quality sentence embedding. The pooling method should match how the model was trained.

### Projection and normalization

Some models add a learned **projection layer** after pooling:

```text
Transformer output → pooling → projection → final embedding
```

For example, a projection could map a 768-dimensional representation into a 384-dimensional embedding space. This allows the model to produce vectors with the size and geometry used during its embedding training.

Some systems also apply **L2 normalization**. Given a vector `[3, 4]`, its length is:

$$
\sqrt{3^2+4^2}=5
$$

Dividing by its length gives the unit vector `[0.6, 0.8]`. Normalized vectors are convenient when comparing texts with cosine similarity, although the correct choice depends on the model and vector database setup.

## 7. The final embedding

After these steps, our sentence becomes one vector:

```text
"Alice likes machine learning."
             ↓
        Final embedding
             ↓
[0.021, -0.184, 0.732, 0.091, ...]
```

It might have 384, 768, or another number of dimensions. The dimension is determined by the embedding model.

The values do not directly translate into statements such as “dimension 17 means machine learning.” Meaning is distributed across the vector. What matters is how the vector relates to other vectors in the same embedding space.

## 8. How similarity makes search possible

Suppose we embed these texts:

```text
Text A: "How do I build an API using Python?"
Text B: "FastAPI is a framework for creating APIs with Python."
Text C: "The weather is sunny today."
```

If the embedding model has learned useful semantic representations, the vectors for A and B should be closer to each other than either is to C. A vector database can then search for nearby vectors instead of relying only on exact keyword matches.

This is useful because a user may ask:

```text
How can I create a Python web API?
```

while the document may contain:

```text
FastAPI is used to build APIs with Python.
```

The wording is different, but the concepts are related. Embeddings help retrieval capture that relationship.

The actual similarity measure may be cosine similarity, dot product, or another metric chosen for the model. The important rule is that the question and documents should be embedded with a compatible model and compared in the same vector space.

## 9. Where the vector database fits in RAG

In a Retrieval-Augmented Generation (RAG) system, documents are usually prepared before a user asks a question:

```text
PDF or web page
       ↓
Text extraction
       ↓
Chunking
       ↓
Embedding model
       ↓
One vector per chunk
       ↓
Vector database
```

When a question arrives, it goes through the same embedding model:

```text
User question
       ↓
Embedding model
       ↓
Query vector
       ↓
Vector database search
       ↓
Relevant document chunks
       ↓
Language model
       ↓
Answer grounded in the retrieved context
```

The vector database stores the vectors along with useful metadata, such as the source document, page number, or chunk text. It compares the query vector with stored vectors and returns the closest matches.

The language model does not usually read the entire original PDF for every question. It receives the selected chunks as context. This is the retrieval part of RAG; generating the response from that context is the generation part.

## The distinction to remember

There are two related but different uses of the word “embedding”:

```text
Token embedding
  → one vector per token
  → used inside the Transformer

Text embedding
  → one vector for a sentence or document chunk
  → used outside the model for search, RAG, and clustering
```

A GPT-like language model also uses token embeddings internally. That does not mean every GPT model automatically exposes a good final sentence embedding for semantic search. Dedicated embedding models are trained and packaged specifically to turn text into vectors that work well for tasks such as retrieval.

## Final summary

The common path from text to a vector is:

```text
Text
  ↓
Tokenizer: text becomes token IDs
  ↓
Embedding lookup: IDs become token vectors
  ↓
Position information: the model knows token order
  ↓
Transformer: tokens exchange and refine context
  ↓
Pooling/projection: token vectors become one text vector
  ↓
Normalization: optionally puts the vector in a convenient scale
  ↓
Final embedding: stored and compared in a vector database
```

The central idea is simple:

> A final text embedding is a learned numerical representation whose relationships to other vectors can capture useful semantic similarity.

Once this pipeline is clear, the connection between embeddings, semantic search, vector databases, and RAG becomes much easier to understand.
