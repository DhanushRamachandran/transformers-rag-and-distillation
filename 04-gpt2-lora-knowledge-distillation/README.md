# 04 - GPT-2 Fine-Tuning (LoRA) and Knowledge Distillation from TinyLlama

## Objective

Make a small language model (GPT-2, 124M parameters) behave more like a helpful, harmless assistant by:

1. **Parameter-efficient fine-tuning** on preferred ("chosen") assistant responses from Anthropic's HH-RLHF dataset, using a LoRA configuration.
2. **Knowledge distillation** from a larger teacher model (TinyLlama-1.1B-Chat) into the GPT-2 student, combining the usual language-modelling loss with a KL-divergence loss on softened teacher logits.

## Approach

```mermaid
flowchart TB
    D[Anthropic/hh-rlhf<br/>160,800 train / 8,552 test] --> S[Shuffle, sample 500<br/>'chosen' dialogues]
    S --> TOK[Tokenise, max_length 512<br/>labels = input_ids]
    TOK --> FT[Fine-tuning setup<br/>LoRA r=8, alpha=32, dropout 0.05<br/>target: c_attn, c_proj]
    TOK --> KD
    subgraph KD[Knowledge distillation loop]
        direction LR
        ST[Student: GPT-2] --> L1[Cross-entropy loss]
        TE[Teacher: TinyLlama-1.1B-Chat<br/>frozen] --> KL[KL divergence<br/>temperature 2.0]
        ST --> KL
        L1 --> TOT["Total = 0.5·CE + 0.5·T²·KL"]
        KL --> TOT
    end
    KD --> SAVE[Save student to models/]
    SAVE --> GEN[Before / after generation comparison]
```

| Item | Setting |
|---|---|
| Dataset | `Anthropic/hh-rlhf` (`chosen` / `rejected` columns); 500-example random sample (`seed=42`) |
| Teacher | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (float16, frozen) |
| Student | `openai-community/gpt2` |
| LoRA config | `r=8`, `lora_alpha=32`, `lora_dropout=0.05`, `target_modules=["c_attn", "c_proj"]` |
| Fine-tuning | HF `Trainer`, batch 4 x grad-accum 4, lr 2e-4, 1 epoch |
| Distillation | AdamW lr 5e-5, batch 2, temperature 2.0, alpha 0.5, capped at 50 steps (CPU) |
| Tokeniser alignment | Student tokens decoded to text and re-tokenised for the teacher; sequence lengths truncated/padded to match; vocabularies sliced to the shared 32,000 dimensions |

## Results

Distillation loss over the first 50 steps (CPU run):

| Step | Total loss | Task (CE) loss | KD (KL) loss |
|---|---|---|---|
| 0 | 379.03 | 3.41 | 754.65 |
| 10 | 44.68 | 6.87 | 82.49 |
| 20 | 20.40 | 8.68 | 32.11 |
| 30 | 13.81 | 9.12 | 18.49 |
| 40 | 10.88 | 8.78 | 12.97 |
| 50 | **9.99** | 9.42 | **10.55** |

- The KD loss fell by about **98.6%** (754.6 -> 10.5) in 50 steps: the student's output distribution moved quickly toward the teacher's.
- The task cross-entropy **rose** (3.4 -> 9.4), so the student traded language-modelling accuracy for matching the teacher. With alpha = 0.5 and a KD term that starts about 200x larger, the KL term dominates early training.
- The before/after generation comparison cell was interrupted in the recorded run, so no qualitative samples are reported.

## How to run

```bash
# from the repository root
pip install -r requirements.txt
cd 04-gpt2-lora-knowledge-distillation
jupyter notebook gpt2_lora_knowledge_distillation.ipynb
```

- The dataset (~325 MB) is downloaded automatically from the Hugging Face Hub and cached to `data/hh-rlhf/` (git-ignored).
- The distilled student (~475 MB `model.safetensors`) is saved to `models/` (git-ignored). The cells that reload from `models/` need that checkpoint, so run the training cells first.
- A GPU is recommended; on CPU the distillation loop is limited to 50 steps.

## Notes and limitations

This is an exploratory assignment run on a CPU, and these are the main caveats:

- **LoRA is configured but not applied in the recorded run.** The `get_peft_model(...)` call is commented out, so the `Trainer` step would update all GPT-2 weights. Uncomment it to train only the LoRA adapters.
- **Tokeniser mismatch.** The fine-tuning dataset is tokenised with the *teacher* (TinyLlama) tokeniser, while the student uses GPT-2's vocabulary. For a clean run, tokenise with `student_tokenizer`.
- **Approximate logit alignment.** Positions are aligned by truncating or padding, and vocabularies by slicing to the first 32,000 ids. Because the two tokenisers differ, these ids do not refer to the same tokens. Proper cross-tokeniser distillation would need a vocabulary mapping or a shared tokeniser.
- Only 500 examples and 50 distillation steps were used, so the results show the mechanics rather than a converged model.
- Model weights and the cached dataset are excluded from the repository because of their size.
