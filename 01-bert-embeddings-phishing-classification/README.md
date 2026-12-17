# 01 - BERT Embeddings for Phishing Email Classification

## Objective

Explore how pretrained transformer embeddings can be used as **frozen features** for a downstream text-classification task: detecting phishing emails. The assignment also compares two ways of turning BERT token states into a single email vector, and studies the effect of reducing the embeddings to two dimensions.

## Approach

```mermaid
flowchart LR
    A[Phishing_Email.csv<br/>first 1,000 rows] --> B[Clean: drop nulls<br/>998 emails]
    B --> C1[all-MiniLM-L6-v2<br/>384-d sentence embedding]
    B --> C2[bert-base-uncased<br/>768-d hidden states]
    C2 --> D1[CLS token]
    C2 --> D2[Mean pooling<br/>over attention mask]
    C1 --> E[80/20 stratified split]
    D1 --> E
    D2 --> E
    E --> F[KNN k=5<br/>cosine distance]
    F --> G[Accuracy / F1 / confusion matrix]
```

| Step | Details |
|---|---|
| Data | 998 emails after dropping nulls (596 Safe / 402 Phishing); labels encoded with `LabelEncoder` |
| Main task | `sentence-transformers/all-MiniLM-L6-v2` embeddings (384-d) -> KNN (`k=5`, cosine) |
| Bonus 1 | `bert-base-uncased` (768-d, `max_length=128`): **[CLS]** token vs **attention-masked mean pooling** of the last hidden layer |
| Bonus 2 | Reduce [CLS] embeddings 768 -> 2 with **PCA** and **UMAP**, then KNN (euclidean) |
| Split | `train_test_split(test_size=0.2, stratify=y, random_state=42)` -> 798 train / 200 test |

## Results

**Main task - MiniLM sentence embeddings + KNN (k=5)**

| Metric | Value |
|---|---|
| Accuracy | **0.915** |
| Phishing F1 | 0.90 (precision 0.88, recall 0.91) |
| Safe F1 | 0.93 (precision 0.94, recall 0.92) |

Confusion matrix (test set, n=200):

| | Pred: Phishing | Pred: Safe |
|---|---|---|
| **Actual: Phishing** | 74 | 7 |
| **Actual: Safe** | 10 | 109 |

**Bonus 1 - BERT pooling strategy (KNN k=5)**

| Embedding | F1 (macro) | F1 (weighted) | Accuracy |
|---|---|---|---|
| [CLS] token | 0.9284 | 0.9304 | 0.93 |
| **Mean-pooled tokens** | **0.9530** | **0.9549** | **0.95** |

Mean pooling over all non-padding tokens outperformed the [CLS] vector, which is expected for a BERT model that was not fine-tuned: the raw [CLS] state is not trained to summarise the sentence.

**Bonus 2 - PCA / UMAP:** the code is complete, but the recorded run stopped with an environment conflict (`numba` required NumPy <= 2.2), so no scores are reported. Pinning `numpy<2.3` (see root `requirements.txt`) resolves it.

## How to run

```bash
# from the repository root
pip install -r requirements.txt
# download the dataset into 01-bert-embeddings-phishing-classification/data/ (see data/README.md)
cd 01-bert-embeddings-phishing-classification
jupyter notebook phishing_email_classification.ipynb
```

Runs on CPU in a few minutes (embeddings for ~1,000 emails).

## Notes and limitations

- Only the first 1,000 rows of the ~18.6K-email dataset were used to keep CPU run time low; results on the full dataset may differ.
- Embeddings are frozen (no fine-tuning); the classifier is a simple KNN, so the scores mainly reflect embedding quality.
- Bonus 1 truncates emails to 128 tokens.
- The BERT word-embedding walkthrough provided with the assignment is Chris McCormick's public tutorial ([blog post](http://mccormickml.com/2019/05/14/BERT-word-embeddings-tutorial/)); it is not reproduced here.
