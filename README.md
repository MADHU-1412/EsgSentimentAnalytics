# ESG Sentiment Analytics

**Purpose / Goal**  
I built an end-to-end ESG (Environmental, Social, Governance) news sentiment classification pipeline to detect positive, neutral, and negative ESG signals from company news. The project was designed to demonstrate a production-ready ML workflow: data ingestion, robust text cleaning, feature engineering, a reproducible TF-IDF baseline, and a ready-to-run BERT fine-tuning template for SOTA results. The deliverable was a serialized baseline pipeline (`esg_tfidf_baseline.joblib`) and a notebook demonstrating the full flow.

---

## Key quantified outcomes (synthetic demo run)
> These numbers came from running the included pipeline on the provided synthetic demo dataset.

- **Baseline model:** TF-IDF (unigrams + bigrams) + Logistic Regression (class_weight='balanced')  
- **Saved artifact:** `esg_tfidf_baseline.joblib`  
- **Test set size:** 600 samples (20% split)  
- **Accuracy:** **54.83%**  
- **Macro F1:** **0.5179** (~0.52)  
- **Per-class behavior:** model achieved very high recall on `negative` (1.00) but low recall on `neutral` and `positive`, indicating class-wise prediction skew due to synthetic text patterns.  
- **Practical impact (expected with real data & BERT):** projected **+25–40 F1 points** after fine-tuning transformer models on a high-quality labeled dataset; expected production Macro F1 target: **0.75–0.88**.

---

## Why this matters (business & societal impact)
- **Investment decisions:** Early detection of ESG-positive or ESG-negative news enables portfolio managers to identify sustainable investment opportunities or downside risks faster.  
- **Regulatory & compliance:** Automated ESG monitoring reduces manual review workloads for compliance teams and surfaces potential governance or environmental issues sooner.  
- **Corporate reputation:** Companies can track sentiment trends and respond proactively to negative coverage to reduce reputational damage.

---

## What I implemented (summary)
- **Data ingestion** with a synthetic generator for immediate reproducibility (easy swap to real CSV / Kaggle data).  
- **Robust cleaning** (`clean_text`) removing HTML, URLs, non-ASCII characters and normalizing whitespace.  
- **Optional spaCy preprocessing** path for lemmatization and stopword removal.  
- **Feature engineering** including:
  - `esg_keyword_density` — fraction of ESG-related keywords per article.
  - `company_rep_index` — rolling, prior-sentiment mean per company (window=5, shifted to avoid leakage).
  - `headline_volatility` — rolling std dev of sentiment scores as a proxy for short-term reputation volatility.
- **Baseline model:** TF-IDF (1-2 grams, max_features=20k) + LogisticRegression (balanced).  
- **BERT template:** Hugging Face `transformers` training template included for Colab/GPU (distilbert example, tokenizer, training args).  
- **Persistence:** Baseline pipeline saved with `joblib` for quick inference/deployment.

---

## How to reproduce (local / Colab)
1. Clone repo:
   ```bash
   git clone https://github.com/MADHU-1412/EsgSentimentAnalytics.git
   cd EsgSentimentAnalytics
