# Transformers, RAG and Knowledge Distillation

Hands-on assignments from the **Generative AI** course in the **MS in Applied Data Science** program at the **University of Chicago**. The four projects move from transformer embeddings, through retrieval-augmented generation and the attention mechanism, to fine-tuning and distilling a language model.

| # | Assignment | Topic | Key techniques | Key result |
|---|---|---|---|---|
| 01 | [BERT Embeddings - Phishing Classification](01-bert-embeddings-phishing-classification/) | Transformer embeddings as features | Sentence-Transformers, BERT [CLS] vs mean pooling, KNN, PCA/UMAP | **0.953 macro-F1** with mean-pooled BERT embeddings (vs 0.928 for [CLS]) |
| 02 | [RAG + RAGAS Evaluation](02-rag-faiss-ragas-evaluation/) | Retrieval-augmented QA over research papers | PyMuPDF, chunking, MiniLM embeddings, FAISS, Llama 3.1 8B (Ollama), RAGAS | Context precision **1.00**, recall **0.80**, faithfulness **0.70**, answer relevancy **0.39** |
| 03 | [Self-Attention from Scratch](03-self-attention-from-scratch/) | The attention mechanism | Q/K/V projections, scaled dot-product, softmax, `nn.Module` | Perturbing one embedding moves **70-98%** of every token's attention to it |
| 04 | [GPT-2 LoRA + Knowledge Distillation](04-gpt2-lora-knowledge-distillation/) | Efficient fine-tuning and model compression | PEFT/LoRA, HF Trainer, teacher-student KD (TinyLlama -> GPT-2), KL divergence | KD loss reduced **754.6 -> 10.5** in 50 steps |

## Learning path

```mermaid
flowchart LR
    A[01 Embeddings<br/>represent text] --> B[02 RAG<br/>retrieve and ground]
    B --> C[03 Attention<br/>how transformers work]
    C --> D[04 Fine-tuning and distillation<br/>adapt and compress LLMs]
```

## Repository structure

```
transformers-rag-and-distillation/
├── 01-bert-embeddings-phishing-classification/
│   ├── phishing_email_classification.ipynb
│   ├── data/README.md                 # how to get the dataset
│   └── README.md
├── 02-rag-faiss-ragas-evaluation/
│   ├── rag_ragas_evaluation.ipynb
│   ├── assets/ragas_scores.png
│   ├── data/README.md                 # links to the two papers
│   └── README.md
├── 03-self-attention-from-scratch/
│   ├── self_attention_from_scratch.ipynb
│   ├── assets/                        # attention heatmaps
│   └── README.md
├── 04-gpt2-lora-knowledge-distillation/
│   ├── gpt2_lora_knowledge_distillation.ipynb
│   └── README.md
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Data

Large datasets, model weights, vector indexes and copyrighted PDFs are **not committed**. Each folder README explains how to get them.

| Assignment | Dataset | Source | Size | Schema / contents | In repo? |
|---|---|---|---|---|---|
| 01 | Phishing Email dataset | [Kaggle](https://www.kaggle.com/datasets/subhajournal/phishingemails) | ~50 MB, ~18.6K emails (1,000-row subset used) | `Email Text` (str), `Email Type` (`Safe Email` / `Phishing Email`) | No - download to `data/` |
| 02 | Two research papers (F. Bousetouane) | [arXiv:2501.00881](https://arxiv.org/abs/2501.00881), [arXiv:2501.18033](https://arxiv.org/abs/2501.18033) | ~20 MB PDFs -> 412 text chunks | Unstructured text | No - download to `data/` |
| 02 | FAISS index | Built by the notebook | ~0.8 MB | 384-d MiniLM vectors + docstore | No - regenerated |
| 03 | Toy sentence | Defined in code | - | 6 tokens, random 4-d embeddings | Yes (in code) |
| 04 | `Anthropic/hh-rlhf` | [Hugging Face](https://huggingface.co/datasets/Anthropic/hh-rlhf) | ~325 MB; 160,800 train / 8,552 test | `chosen`, `rejected` dialogue strings | No - auto-downloaded |
| 04 | Distilled GPT-2 student | Produced by the notebook | ~475 MB | `model.safetensors` + config | No - regenerated |

## Setup

```bash
git clone https://github.com/DhanushRamachandran/transformers-rag-and-distillation.git
cd transformers-rag-and-distillation

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env             # add OPENAI_API_KEY (only needed for 02's RAGAS judge)
```

Additional requirements:

- **Assignment 02** needs [Ollama](https://ollama.com/) running locally with `llama3.1:8b` pulled.
- **Assignment 04** benefits from a GPU; the CPU run limits distillation to 50 steps.

Then open the notebook in each folder. See the folder READMEs for details.

## Tech stack

- **Language and notebooks:** Python 3.11+, Jupyter
- **Deep learning:** PyTorch, Hugging Face Transformers, Datasets, PEFT, Accelerate
- **Embeddings and retrieval:** Sentence-Transformers, FAISS, LangChain, PyMuPDF
- **LLMs:** BERT, MiniLM, GPT-2, TinyLlama-1.1B-Chat, Llama 3.1 8B (Ollama), GPT-3.5-turbo (evaluation judge)
- **Evaluation and ML:** RAGAS, scikit-learn, UMAP
- **Visualisation:** Matplotlib

## Acknowledgements

- Coursework for the **Generative AI** course, MS in Applied Data Science, **The University of Chicago**.
- Research papers by **Dr. Fouad Bousetouane** (UChicago), used as the RAG corpus.
- Reference material: Chris McCormick's [BERT Word Embeddings tutorial](http://mccormickml.com/2019/05/14/BERT-word-embeddings-tutorial/) and Sebastian Raschka's [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch).
- Datasets: the Kaggle Phishing Email dataset and Anthropic's [HH-RLHF](https://huggingface.co/datasets/Anthropic/hh-rlhf).

---

**Author:** Dhanush Ramachandran - [GitHub](https://github.com/DhanushRamachandran)
