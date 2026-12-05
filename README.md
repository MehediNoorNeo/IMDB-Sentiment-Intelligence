# IMDB Sentiment Intelligence

A production-quality NLP analytics and sentiment classification dashboard built with **Streamlit**, **PyTorch**, and **Scikit-learn** around a trained Recurrent Neural Network (RNN) on the 50,000-review IMDB movie dataset.

**Live Streamlit App:** [https://mehedinoorneo-imdb-sentiment-intelligence-app-4l4k5r.streamlit.app/](https://mehedinoorneo-imdb-sentiment-intelligence-app-4l4k5r.streamlit.app/)

---

## Project Overview

**IMDB Sentiment Intelligence** operationalizes an existing PyTorch RNN sentiment classifier (`models/rnn_model.pth`) and its pre-fitted 5,000-feature TF-IDF vectorizer (`models/tfidf_vectorizer.pkl`) into a six-page research and analytics platform:

1. **Overview Dashboard** (`pages/1_Overview.py`) — Executive KPI summary, dataset composition, architecture diagram, model specifications, and recorded epoch last-batch training loss visualization.
2. **Sentiment Prediction** (`pages/2_Sentiment_Prediction.py`) — Interactive single-review inference with live character/word counts, sample review presets, score probability bar, preprocessing trace inspector, and matched vocabulary feature weights.
3. **Batch Sentiment Analysis** (`pages/3_Batch_Analysis.py`) — Validated CSV upload (up to 25 MB), custom review column mapping, optional ground-truth label comparison, memory-bounded batched RNN scoring, confidence analytics, and formula-injection-safe CSV export.
4. **Dataset Explorer** (`pages/4_Dataset_Explorer.py`) — Read-only corpus audit (50,000 total, 418 duplicates, 49,582 deduplicated reviews), sentiment balance charts, review length distributions, top frequent terms by sentiment, optional word clouds, and searchable paginated review browsing.
5. **Model Evaluation** (`pages/5_Model_Evaluation.py`) — Dynamic reconstruction of the original 9,917-sample test split (`test_size=0.2`, `random_state=42`) computing Accuracy, Precision, Recall, F1-Score, ROC-AUC, Specificity, Seaborn confusion matrix heatmap, ROC curve, Precision–Recall curve, classification report, and probability distribution plots.
6. **Methodology & About** (`pages/6_Methodology.py`) — Full technical documentation of the NLP pipeline, single-timestep RNN formulation, training hyperparameters, and honest disclosure of methodological limitations.

---

## Verified Model & Evaluation Summary

| Metric / Artifact | Value | Notes |
| --- | --- | --- |
| Original Dataset Records | 50,000 | 25,000 positive / 25,000 negative |
| Deduplicated Records | 49,582 | 418 duplicate reviews removed (24,884 pos / 24,698 neg) |
| Train / Test Split | 39,665 / 9,917 | 80% / 20% (`random_state=42`) |
| Architecture | `nn.RNN(5000, 128, 1, batch_first=True)` + `nn.Linear(128, 1)` | Single-timestep (`unsqueeze(1)`), 656,769 parameters |
| Reconstructed Test Accuracy | **85.54%** (`0.855400`) | Matches notebook output (`0.855399818493496`) |
| Precision / Recall / F1 (Pos = 1) | 84.68% / 86.92% / 85.79% | Decision threshold `> 0.50` |
| ROC-AUC / Specificity | 0.9347 / 84.15% | Confusion matrix: TN=4,156, FP=783, FN=651, TP=4,327 |

### Important Methodological Disclosures

- **Single Recurrent Timestep:** The saved RNN receives each 5,000-dimensional TF-IDF vector reshaped to `(batch_size, 1, 5000)`. It does **not** process individual words across sequential timesteps.
- **Exact Legacy Preprocessing Parity:** The notebook strips punctuation (`[^A-Za-z0-9\s]`) before HTML tags (`<.*?>`) and removes English stopwords via `text.replace(word, "")`. This behavior is preserved verbatim in `src/preprocessing.py` so inference matches `models/tfidf_vectorizer.pkl`. Correcting these steps requires refitting the vectorizer and retraining the model.
- **Vocabulary Leakage:** In `RNN_for_sentiment_analysis.ipynb`, `TfidfVectorizer(max_features=5000)` was fitted on all 49,582 deduplicated reviews prior to `train_test_split`. The evaluation page reproduces that original split transparently and explicitly notes this leakage.
- **Training Loss Curve:** `assets/training_loss.png` records the final mini-batch `BCELoss` at the end of each epoch (Epochs 1–10), rather than the epoch-average loss.

---

## Project Structure

```text
04_RNN (NLP)/
├── app.py                          # Multipage router and shared sidebar status
├── pages/
│   ├── 1_Overview.py               # Executive dashboard and training overview
│   ├── 2_Sentiment_Prediction.py   # Single-review interactive inference
│   ├── 3_Batch_Analysis.py         # CSV batch scoring, analytics, and export
│   ├── 4_Dataset_Explorer.py       # Corpus EDA, term frequencies, and search
│   ├── 5_Model_Evaluation.py       # Dynamic test-set evaluation and curves
│   └── 6_Methodology.py            # Technical pipeline and architecture docs
├── src/
│   ├── __init__.py
│   ├── config.py                   # Palette, paths, and notebook constants
│   ├── model.py                    # PyTorch RNN definition and safe loading
│   ├── preprocessing.py            # Exact legacy pipeline and EDA tokenization
│   ├── prediction.py               # Single and memory-safe batch inference
│   ├── data_loader.py              # Dataset audit, CSV validation, safe export
│   ├── evaluation.py               # Dynamic scikit-learn metrics and curves
│   ├── resources.py                # Streamlit @st.cache_resource / @st.cache_data
│   ├── visualization.py            # Plotly, Matplotlib, and Seaborn charts
│   └── ui.py                       # Research CSS design system and components
├── models/
│   ├── rnn_model.pth               # Saved PyTorch RNN state_dict and metadata
│   └── tfidf_vectorizer.pkl        # Saved pre-fitted TF-IDF vectorizer (5,000)
├── assets/
│   └── training_loss.png           # Recorded epoch last-batch loss figure
├── data/
│   └── sample_reviews.csv          # Sample CSV for testing Batch Analysis
├── .streamlit/
│   └── config.toml                 # Light research theme and 25 MB upload limit
├── RNN_for_sentiment_analysis.ipynb
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Setup & Execution

### 1. Environment & Dependencies

Activate your Python environment (tested with Python 3.11) and install dependencies:

```bash
pip install -r requirements.txt
```

### 2. NLTK Resources

Download the required NLTK tokenizer and stopword corpora (the app also verifies and attempts automatic download on startup when online):

```bash
python -m nltk.downloader punkt punkt_tab stopwords
```

### 3. Dataset Placement

Ensure `IMDB Dataset.csv` (the 50,000-review Kaggle IMDB Movie Reviews CSV) is placed in one of the following locations:

- `data/IMDB Dataset.csv`
- `IMDB Dataset.csv` (project root)

### 4. Launch the Dashboard

```bash
streamlit run app.py
```

The application automatically uses CUDA when a compatible GPU is available and safely falls back to CPU (`map_location`) otherwise.

---

## Security & Reliability Practices

- **Trusted Model Loading Only:** `src/model.py` loads only the project's `models/rnn_model.pth` checkpoint using `weights_only=True` and never executes or loads user-uploaded model files.
- **CSV Upload Hardening:** Enforces `.csv` extension checks, non-empty validation, 25 MB upload size cap, multi-encoding fallback (`utf-8`, `utf-8-sig`, `latin-1`), and graceful skipping of empty/missing review cells.
- **Safe CSV Export:** Neutralizes leading spreadsheet formula prefixes (`=`, `+`, `-`, `@`, `\t`, `\r`) in string columns before download.
- **Caching:** Model and vectorizer are cached once via `st.cache_resource`; dataset audits, EDA term counts, and test-set evaluation results are cached via `st.cache_data`.
