# Data - Phishing Email Dataset

The dataset is **not committed** to this repository (the CSV is ~50 MB).

| Item | Details |
|---|---|
| Source | Kaggle - [Phishing Email Detection](https://www.kaggle.com/datasets/subhajournal/phishingemails) (also mirrored on [Hugging Face](https://huggingface.co/datasets/zefang-liu/phishing-email-dataset)) |
| File | `Phishing_Email.csv` (~50 MB, ~18.6K emails) |
| Columns | unnamed index, `Email Text` (raw email body), `Email Type` (`Safe Email` / `Phishing Email`) |
| Subset used | First 1,000 rows -> 998 after dropping nulls (596 Safe / 402 Phishing) |

## Setup

Download the CSV and save it here as:

```
01-bert-embeddings-phishing-classification/data/Phishing_Email.csv
```
