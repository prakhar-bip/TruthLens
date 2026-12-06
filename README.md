# 🔍 TruthLens: Core ML News Credibility & Bias Analyzer

TruthLens is an end-to-end **pure Core Machine Learning & Classical NLP** web application for evaluating news articles. It uses scikit-learn pipelines, stylometric feature engineering, VADER sentiment analysis, linear feature attribution, and unsupervised TF-IDF sentence centrality — with **zero LLMs or external generative APIs** — and is configured for one-click deployment on **Render** and **Vercel**.

---

## 🛠️ Tech Stack

### 1. Core Machine Learning & Classical NLP
* **scikit-learn (`1.6.1`)**: Full raw-text `Pipeline` + `FeatureUnion` combining:
  * **Word N-Gram TF-IDF** (`1-2` n-grams with sublinear TF scaling)
  * **Character N-Gram TF-IDF** (`3-5` `char_wb` n-grams to capture punctuation/morphological patterns)
  * **Stylometric Feature Engineering** (`StylometricTransformer` + `StandardScaler` extracting 11 quantitative linguistic features: log word count, average word/sentence length, lexical diversity, uppercase ratio, all-caps word ratio, exclamation/question/digit densities, and sensational/attribution cue ratios)
  * **Stratified 5-Fold Cross-Validation Model Selection**: Evaluates `LogisticRegression`, `SGDClassifier`, and `CalibratedClassifierCV(LinearSVC)` and exports the highest-performing pipeline per task.
* **NLTK (`SnowballStemmer` + bundled `VADER`)**: Offline-safe stemming (`text_processor.py`) and lexicon-based sentiment polarity scoring (`app/nltk_data/sentiment/vader_lexicon.zip`).
* **Linear Explainability & Extractive Centrality**:
  * Computes per-token contributions (`x_tfidf * coef`) to expose the exact n-grams driving Credibility and Political Bias predictions.
  * Ranks key sentences using unsupervised TF-IDF cosine similarity to the document centroid.
* **Joblib & NumPy / SciPy**: Compressed pipeline serialization (`.joblib`) and numerical computation.

### 2. Backend & API
* **FastAPI**: REST API (`/api/analyze`, `/api/health`, `/api/model-info`) and HTML dashboard delivery.
* **Uvicorn**: ASGI server for local execution and Render hosting.
* **Pydantic**: Strict request payload validation (`10`–`25,000` characters).

### 3. Frontend
* **HTML5 / Vanilla CSS3 / ES6+ JavaScript**: Dark glassmorphic single-page dashboard featuring a radial Truth Score gauge, VADER sentiment split bars, Political Lean slider, ML token-weight pills, stylometric telemetry grid, and extractive key sentences.

### 4. Testing & Deployment
* **pytest** & **Starlette `TestClient`**: Tests preprocessing, stylometric features, ML inference & explainability, API routes, Vercel ASGI entrypoint, and end-to-end pipeline training roundtrips.
* **Render (`render.yaml`)** & **Vercel (`vercel.json` + `api/index.py`)**: Production-ready deployment configurations.

---

## 📁 Project Structure

```text
truthlens/
├── api/
│   └── index.py                      # Vercel serverless ASGI entrypoint
├── app/
│   ├── main.py                       # FastAPI app & routes
│   ├── ml/
│   │   ├── features.py               # TextCleaner & StylometricTransformer
│   │   └── train.py                  # Training, 5-fold CV & export CLI
│   ├── models/
│   │   ├── credibility_pipeline.joblib
│   │   ├── bias_pipeline.joblib
│   │   └── model_metadata.json
│   ├── nltk_data/
│   │   └── sentiment/
│   │       └── vader_lexicon.zip     # Bundled offline VADER lexicon
│   ├── services/
│   │   └── analyzer.py               # ML inference & explainability service
│   └── utils/
│       └── text_processor.py         # Offline SnowballStemmer + sentence splitter
├── data/
│   ├── generate_data.py              # Deterministic corpus generator (1,200 rows/task)
│   ├── news_dataset.csv
│   └── bias_dataset.csv
├── frontend/
│   └── index.html                    # Web UI dashboard
├── notebooks/
│   └── model_training.ipynb          # Notebook wrapper & metrics exploration
├── tests/
│   └── test_app.py                   # Automated test suite
├── render.yaml                       # Render Blueprint config
├── vercel.json                       # Vercel Serverless config
├── .vercelignore
├── requirements.txt                  # Production dependencies (Core ML + FastAPI)
├── requirements-dev.txt              # Testing & notebook dependencies
└── README.md
```

---

## ⚙️ Local Setup & Running

### 1. Install Dependencies
```bash
pip install -r requirements-dev.txt
```
*(For production-only inference + training without test/notebook tools, `pip install -r requirements.txt` is sufficient.)*

### 2. Regenerate Datasets & Train the Core ML Pipelines (Optional)
Pre-trained `.joblib` pipelines are already committed in `app/models/`. To regenerate data and retrain from scratch:
```bash
python data/generate_data.py
python -m app.ml.train
```

### 3. Run the Application
```bash
uvicorn app.main:app --reload
```
* **Dashboard UI**: `http://127.0.0.1:8000`
* **API Health Check**: `http://127.0.0.1:8000/api/health`
* **Model Telemetry**: `http://127.0.0.1:8000/api/model-info`
* **Interactive Swagger Docs**: `http://127.0.0.1:8000/docs`

### 4. Run Tests
```bash
python -m pytest tests/ -v
```

---

## ☁️ Deployment

### Deploy on Render
This repository includes a `render.yaml` Blueprint:
1. Push your repository to GitHub.
2. Open the [Render Dashboard](https://render.com/), choose **New -> Blueprint**, and connect your repo.
3. Render automatically reads `render.yaml`, installs `requirements.txt`, executes `python -m app.ml.train`, and starts Uvicorn on `$PORT` with `/api/health` health checks.

### Deploy on Vercel
This repository includes `vercel.json`, `api/index.py`, and `.vercelignore` with slim dependencies and an offline-bundled VADER lexicon (zero runtime filesystem writes or downloads):
1. Push your repository to GitHub.
2. Import the repository in the [Vercel Dashboard](https://vercel.com/) (or run `vercel --prod` with the Vercel CLI).
3. Vercel routes all traffic through `api/index.py` using `@vercel/python`, serving both the frontend dashboard (`/`) and the FastAPI endpoints (`/api/*`).
