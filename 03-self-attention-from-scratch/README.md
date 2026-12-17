# 03 - Self-Attention from Scratch

## Objective

Implement scaled dot-product self-attention step by step in PyTorch, visualise every intermediate matrix, and run an experiment that shows **why** attention weights shift when a token's embedding changes.

## Approach

```mermaid
flowchart LR
    T["Tokens<br/>'I like walking on the street'"] --> X["Embeddings X<br/>6 x 4"]
    X --> Q["Q = X Wq"]
    X --> K["K = X Wk"]
    X --> V["V = X Wv"]
    Q --> S["Scores = Q Kᵀ / √d_k"]
    K --> S
    S --> W["Weights = softmax(scores)"]
    W --> Z["Z = Weights · V<br/>6 x 3"]
    V --> Z
```

1. **Input** - six tokens with random 4-d embeddings (`torch.manual_seed(42)`).
2. **Projections** - random `W_q`, `W_k`, `W_v` of shape 4 x 3.
3. **Scores** - `Q Kᵀ / √3`, a 6 x 6 matrix.
4. **Weights** - row-wise softmax (each row sums to 1).
5. **Context vectors** - `Z = weights @ V`.
6. **Module** - the same computation packaged as a `SelfAttention(nn.Module)` class, following the design of `SelfAttention_v1` in Sebastian Raschka's *Build a Large Language Model (From Scratch)*.
7. **Experiment** - replace the embedding of "walking" with `[2, 2, 0, 0]` and compare attention maps before and after.

## Results

**Baseline attention** - with random embeddings, every token attends most strongly to "I" (32.8%-50.8% of each row), and "I" attends to itself at 50.8%.

![Self-attention heatmap](assets/03_self_attention_heatmap.png)

**Perturbation experiment** - after enlarging the "walking" embedding, it dominates every row:

| Query token | Most-attended token after perturbation | Weight |
|---|---|---|
| I | walking | 92.6% |
| like | walking | 75.5% |
| walking | walking | 97.9% |
| on | walking | 87.9% |
| the | walking | 83.9% |
| street | walking | 69.9% |

![Attention shift after perturbation](assets/04_perturbation_attention_shift.png)

**Why:** a larger embedding produces a larger key vector, so its dot product with every query increases. Softmax is exponential, so even a moderate increase in one score concentrates almost all of the probability mass on that token. This shows why attention is sensitive to embedding magnitude, and why transformers rely on scaling (`1/√d_k`) and layer normalisation.

Other figures: [input embeddings](assets/01_input_embeddings.png), [softmax weights](assets/02_attention_weights_softmax.png).

## How to run

```bash
pip install torch matplotlib numpy
jupyter notebook self_attention_from_scratch.ipynb
```

Runs on CPU in seconds.

## Notes and limitations

- Embeddings and projection matrices are random, not learned, so the attention patterns show the mechanics rather than linguistic meaning.
- Single head, no causal mask and no trainable training loop; multi-head and causal attention are natural extensions.
- Reference material: Sebastian Raschka's chapter 3 notebook in [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch03). It is not redistributed here.
