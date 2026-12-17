# 02 - RAG over Research Papers with FAISS + RAGAS Evaluation

## Objective

Build a retrieval-augmented generation (RAG) question-answering pipeline over two research papers and **evaluate it quantitatively** with RAGAS, then diagnose where retrieval or generation falls short.

## Approach

```mermaid
flowchart LR
    A[2 research PDFs] -->|PyMuPDF| B[Raw text]
    B -->|RecursiveCharacterTextSplitter<br/>400 chars, 75 overlap| C[412 chunks]
    C -->|all-MiniLM-L6-v2| D[(FAISS index)]
    Q[User question] --> R[Retriever k=3]
    D --> R
    R --> P[Grounded prompt]
    P --> L[Llama 3.1 8B<br/>via Ollama, temp 0]
    L --> ANS[Answer]
    ANS --> E[RAGAS<br/>judge: gpt-3.5-turbo]
    GT[Human reference answers] --> E
```

| Component | Choice |
|---|---|
| Documents | *Agentic Systems: A Guide to Transforming Industries with Vertical AI Agents* and *Generative AI for Vision: A Comprehensive Study of Frameworks and Applications* (F. Bousetouane) |
| Parsing | PyMuPDF (`fitz`) |
| Chunking | `RecursiveCharacterTextSplitter` - 400 characters, 75 overlap -> **412 chunks** |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector store | FAISS (persisted locally), top-k = 3 |
| Generator | `llama3.1:8b` via Ollama, temperature 0, "answer only from context" prompt |
| Evaluation | RAGAS - faithfulness, answer relevancy, context precision, context recall; judge LLM `gpt-3.5-turbo`; 5 questions with hand-written reference answers |

## Results

**Average RAGAS scores (5 questions)**

| Metric | Score | Interpretation |
|---|---|---|
| Context precision | **1.00** | Relevant chunks are always ranked at the top |
| Context recall | **0.80** | Retrieval covers the reference answer except for Q4 |
| Faithfulness | **0.70** | The 8B model sometimes adds claims not in the context |
| Answer relevancy | **0.39** | Main weakness: answers drift from the question |

**Per-question scores**

| # | Question | Faithfulness | Answer relevancy | Context precision | Context recall |
|---|---|---|---|---|---|
| Q1 | Shortcomings of traditional SaaS platforms | 0.57 | 0.96 | 1.0 | 1.0 |
| Q2 | How agentic systems improve enterprise decision-making | 0.86 | 0.00 | 1.0 | 1.0 |
| Q3 | Advantages of diffusion models over GANs | 0.86 | 1.00 | 1.0 | 1.0 |
| Q4 | Real-world use case of vision-language models | 0.50 | 0.00 | 1.0 | 0.0 |
| Q5 | Integrating vision generative models into agentic systems | 0.71 | 0.00 | 1.0 | 1.0 |

![RAGAS scores](assets/ragas_scores.png)

**Key findings**

- Retrieval is strong: perfect context precision on all five questions.
- Q3 performed best because the paper has a dedicated section on diffusion-model advantages.
- Q4 failed on recall: the relevant use case is spread across both papers, and `k=3` did not retrieve enough chunks.
- Q1 shows high relevance but low faithfulness, which points to the model filling gaps from its own knowledge.
- The generation side is the bottleneck. Proposed fixes: a larger instruction-tuned generator, smaller chunks, a stricter "use only the context" prompt, and a cross-encoder reranker.

## How to run

```bash
# from the repository root
pip install -r requirements.txt
cp .env.example .env            # add your OPENAI_API_KEY (used only by the RAGAS judge)
ollama pull llama3.1:8b         # local generator (Ollama must be running)
# download the two papers into 02-rag-faiss-ragas-evaluation/data/ (see data/README.md)
cd 02-rag-faiss-ragas-evaluation
jupyter notebook rag_ragas_evaluation.ipynb
```

The FAISS index is built on the first run and saved to `./faiss_db/` (git-ignored).

## Notes and limitations

- Only 5 evaluation questions, so the averages are indicative rather than statistically robust.
- Answer relevancy from RAGAS depends on the judge model; the judge returned 1 generation instead of 3 for some samples (logged as a warning in the notebook).
- The research PDFs are not included in the repository; see `data/README.md`.
