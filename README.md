# 🔍 TruthLens: AI News Credibility & Bias Analyzer

TruthLens is a high-fidelity, end-to-end AI/ML web application designed to help users evaluate, fact-check, and analyze online articles. By pasting text into the interface, users receive an instant credibility rating, sentiment distribution, political lean analysis, and a structured AI fact-check breakdown.

This repository represents the graduation/capstone project for the machine learning and web application course.

---

## 🛠️ Tech Stack Used

TruthLens is built using a modern, lightweight, and robust stack across the machine learning pipeline, backend API, and frontend interface:

### 1. Core Languages
* **Python (v3.13.5)**: Core language for data engineering, ML training, and backend services.
* **HTML5 / CSS3**: Markup and custom styling for the web dashboard.
* **JavaScript (ES6+)**: Handles frontend client logic, API calls, dynamic chart animations, and gauge updates.

### 2. Machine Learning & Natural Language Processing (NLP)
* **scikit-learn**: Used to build and train the TF-IDF feature extractors and Logistic Regression classifiers.
* **NLTK (Natural Language Toolkit)**: Orchestrates the NLP preprocessing pipeline (tokenization, wordnet lemmatization, stopword extraction) and VADER sentiment intensity analysis.
* **pandas & numpy**: Used for data loading, dataset cleaning, structuring, and exploratory data analysis (EDA).
* **pickle**: Serialization format used to export and load trained models and vectorizers.

### 3. Backend & API Services
* **FastAPI**: A high-performance web framework for building APIs with Python, utilized for routing and handling prediction payloads.
* **Uvicorn**: ASGI server implementation for running the FastAPI application.
* **Pydantic**: Data validation and settings management using python type annotations for API request payloads.
* **python-dotenv**: Handles local environment configuration loading (e.g. OpenAI keys).

### 4. Third-Party Integrations
* **OpenAI API (GPT-3.5-Turbo)**: Performs structured semantic fact-checking and generates summary reports. Falls back gracefully to local heuristic analysis if credentials are not configured.

### 5. Web Interface & Design
* **Vanilla CSS**: Premium dark-mode user interface designed with a modern glassmorphic look, radial backdrop blur filters, gradient accents, flexbox/grid layouts, and micro-animations.
* **Google Fonts**: Custom typography using *Outfit* (headings) and *Inter* (body text).
* **Inline SVG**: Dynamic, scalable graphical icons and animated radial gauges.

### 6. Testing & Development Tooling
* **pytest**: Runs the automated unit test suite.
* **Starlette TestClient**: Simulates API client calls inside testing environments.

---

## 🚀 Core Features

- **Credibility & Truth Score**: A binary classifier (Real vs. Fake) trained on TF-IDF features using a Logistic Regression model. Returns a live `0-100%` credibility rating.
- **Sentiment Analysis**: Computes positive, neutral, and negative sentiment distribution using NLTK's VADER Sentiment Intensity Analyzer.
- **Political Bias Classification**: A multi-class classifier (Left vs. Center vs. Right) that identifies the political lean of the text.
- **AI-Powered Fact-Checking**: Automatically extracts key claims and generates summaries/verdicts. Integrates with the OpenAI API (with a robust rule-based local fallback if no API key is provided).
- **Premium Glassmorphic Interface**: A responsive, dark-mode single-page dashboard featuring radial gauges, glowing buttons, interactive political sliders, and custom typography.

---

## 📁 Project Structure

The project has been organized according to the following architecture:

```text
truthlens/
├── app/
│   ├── main.py              # FastAPI application & entry point
│   ├── models/              # Trained ML models (Pickle files)
│   │   ├── classification_model.pkl
│   │   ├── vectorizer.pkl
│   │   ├── bias_model.pkl
│   │   └── bias_vectorizer.pkl
│   ├── services/            # Core business logic (Analyzer engine)
│   │   └── analyzer.py
│   ├── utils/               # Shared helper utilities (NLP Preprocessing)
│   │   └── text_processor.py
│   └── __init__.py
├── data/                    # Synthetic training datasets
│   ├── generate_data.py     # Dataset generator script
│   ├── news_dataset.csv     # Real/Fake news data (300 samples)
│   └── bias_dataset.csv     # Political bias data (300 samples)
├── frontend/                # Static files & Web UI
│   └── index.html           # Main web dashboard interface
├── notebooks/               # Model development and research
│   └── model_training.ipynb # Jupyter notebook documenting EDA and ML training
├── tests/                   # Pytest suite
│   └── test_app.py          # API and unit tests
├── .gitignore               # Ignored local configurations and caches
├── requirements.txt         # Dependencies list
└── README.md                # Project documentation
```

---

## 🤖 Machine Learning Models

Model details and metrics can be reviewed in the Jupyter Notebook: [model_training.ipynb](file:///c:/Users/prakh/OneDrive/Desktop/TruthLens/notebooks/model_training.ipynb).

| Classifier | Algorithm | Features | Training Accuracy | Evaluation |
| :--- | :--- | :--- | :--- | :--- |
| **Credibility (Real/Fake)** | Logistic Regression | TF-IDF (5,000 max features) | `100.0%` | Tested on synthetic test split |
| **Political Bias (L/C/R)** | Multinomial Logistic Regression | TF-IDF (5,000 max features) | `100.0%` | Tested on synthetic test split |

*Note: Models are trained on balanced, clean synthetic corpora specifically engineered to represent distinct writing styles, clickbait patterns, and political vocabularies.*

---

## ⚙️ Installation & Setup

### 1. Clone & Set Up Directory
Navigate to the root directory in your terminal:
```bash
cd TruthLens
```

### 2. Install Dependencies
Install all required libraries listed in `requirements.txt`:
```bash
pip install -r requirements.txt
```

### 3. Download NLTK Corpora
Run the following helper command to cache stopwords, wordnet, and the sentiment lexicon locally:
```bash
python -c "import nltk; nltk.download('wordnet'); nltk.download('stopwords'); nltk.download('punkt'); nltk.download('vader_lexicon')"
```

### 4. Configure Environment (Optional)
If you wish to use live OpenAI fact-checking instead of the simulated fallback analyzer, create a `.env` file in the root directory:
```env
OPENAI_API_KEY=your-openai-api-key-here
```

---

## 🖥️ Running the Application

Start the FastAPI local development server using Uvicorn:
```bash
uvicorn app.main:app --reload
```

Once running, navigate to the web interface in your browser:
* **Web UI Dashboard**: [http://127.0.0.1:8000](http://127.0.0.1:8000)
* **Interactive API Documentation**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## 🧪 Running Unit Tests

Run the test suite using pytest via the python module runner (adds CWD to PYTHONPATH):
```bash
python -m pytest tests/
```
