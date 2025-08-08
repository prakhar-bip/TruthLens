import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.utils.text_processor import preprocess_text
from app.services.analyzer import TruthLensAnalyzer

client = TestClient(app)

def test_preprocess_text():
    raw_text = "SHOCKING TRUTH: Bipartisan committee proposes economic bills!"
    processed = preprocess_text(raw_text)
    # Check that punctuation is removed, lowercased, and lemmatized
    assert "shocking" in processed
    assert "truth" in processed
    assert "bipartisan" in processed
    assert "committee" in processed
    assert "proposes" in processed # Verbs remain unchanged with default pos='n'
    assert "bills" not in processed # Nouns get lemmatized
    assert "bill" in processed
    assert "!" not in processed
    assert ":" not in processed

def test_analyzer_results_format():
    analyzer = TruthLensAnalyzer()
    sample_text = (
        "Bipartisan committee proposes economic bill to lower small business taxes. "
        "According to official statements, the policy aims to safeguard biodiversity and improve visitor management."
    )
    result = analyzer.analyze_text(sample_text)
    
    assert "prediction" in result
    assert "confidence" in result
    assert "truth_score" in result
    assert "sentiment" in result
    assert "bias" in result
    assert "ai_breakdown" in result
    
    # Sentiment format
    assert "label" in result["sentiment"]
    assert "score" in result["sentiment"]
    assert "details" in result["sentiment"]
    assert "pos" in result["sentiment"]["details"]
    
    # Bias format
    assert "label" in result["bias"]
    assert "probabilities" in result["bias"]
    
    # AI Breakdown format
    assert "summary" in result["ai_breakdown"]
    assert "claims" in result["ai_breakdown"]
    assert "verdict_reason" in result["ai_breakdown"]
    assert "trustworthiness_markers" in result["ai_breakdown"]

def test_api_read_index():
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "TruthLens" in response.text

def test_api_analyze_valid():
    sample_text = (
        "SHOCKING TRUTH: Hidden government project exposed by anonymous whistleblower! "
        "You won't believe what they are hiding from us! SHARE THIS BEFORE IT IS TAKEN DOWN!"
    )
    response = client.post("/api/analyze", json={"text": sample_text})
    assert response.status_code == 200
    data = response.json()
    assert data["prediction"] == "FAKE"
    assert data["truth_score"] < 50
    assert "bias" in data
    assert "sentiment" in data

def test_api_analyze_too_short():
    response = client.post("/api/analyze", json={"text": "Short"})
    assert response.status_code == 422 # FastAPI validation error for min_length
