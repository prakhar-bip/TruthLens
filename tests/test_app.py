from fastapi.testclient import TestClient

from api.index import app as vercel_app
from app.main import app
from app.ml.features import STYLOMETRIC_FEATURE_NAMES, StylometricTransformer
from app.ml.train import train_all
from app.services.analyzer import TruthLensAnalyzer
from app.utils.text_processor import preprocess_text, split_sentences

client = TestClient(app)
vercel_client = TestClient(vercel_app)


def test_preprocess_text():
    raw_text = "SHOCKING TRUTH: Bipartisan committee proposes economic bills!"
    processed = preprocess_text(raw_text)
    assert "shock" in processed
    assert "truth" in processed
    assert "bipartisan" in processed
    assert "committe" in processed
    assert "bill" in processed
    assert "!" not in processed
    assert ":" not in processed


def test_split_sentences():
    text = "First clear sentence about policy. Second sentence covers economic data! Third?"
    sentences = split_sentences(text)
    assert len(sentences) == 2
    assert sentences[0].startswith("First clear sentence")


def test_stylometric_transformer_shape():
    transformer = StylometricTransformer()
    matrix = transformer.transform([
        "Official data shows 14 percent growth in regional manufacturing.",
        "SHOCKING LEAK! Share this warning right now!!!",
    ])
    assert matrix.shape == (2, len(STYLOMETRIC_FEATURE_NAMES))
    # Second text has exclamation marks and ALL-CAPS word
    assert matrix[1, STYLOMETRIC_FEATURE_NAMES.index("exclamation_density")] > 0
    assert matrix[1, STYLOMETRIC_FEATURE_NAMES.index("all_caps_word_ratio")] > 0


def test_analyzer_results_format_and_no_llm():
    analyzer = TruthLensAnalyzer()
    assert analyzer.models_loaded is True

    sample_text = (
        "Federal regulators published updated guidance on grid reliability following a six-month "
        "technical review. According to the published report, data collected across 18 regional "
        "utilities underwent independent statistical verification."
    )
    result = analyzer.analyze_text(sample_text)

    assert result["prediction"] == "REAL"
    assert result["truth_score"] >= 50
    assert "credibility_probabilities" in result
    assert "sentiment" in result
    assert "bias" in result
    assert "ml_insights" in result
    assert "ai_breakdown" not in result

    ml = result["ml_insights"]
    assert "pipeline_summary" in ml
    assert "credibility_signals" in ml and len(ml["credibility_signals"]) > 0
    assert "bias_signals" in ml
    assert "key_sentences" in ml and len(ml["key_sentences"]) > 0
    assert "linguistic_flags" in ml and len(ml["linguistic_flags"]) > 0
    assert "stylometric_profile" in ml
    assert ml["stylometric_profile"]["word_count"] > 10


def test_analyzer_bias_directions():
    analyzer = TruthLensAnalyzer()

    left_text = (
        "Lawmakers must tax extreme billionaire wealth to fund universal single-payer healthcare "
        "and strengthen labor unions for working families."
    )
    right_text = (
        "Lowering corporate tax rates, cutting burdensome federal regulations, and securing the "
        "national border drive free-market prosperity."
    )

    assert analyzer.analyze_text(left_text)["bias"]["label"] == "LEFT"
    assert analyzer.analyze_text(right_text)["bias"]["label"] == "RIGHT"


def test_api_health_and_model_info():
    health = client.get("/api/health")
    assert health.status_code == 200
    health_data = health.json()
    assert health_data["status"] == "ok"
    assert health_data["models_loaded"] is True
    assert health_data["llm_integrations"] is False

    info = client.get("/api/model-info")
    assert info.status_code == 200
    info_data = info.json()
    assert info_data["llm_integrations"] is False
    assert "credibility" in info_data["tasks"]
    assert "political_bias" in info_data["tasks"]


def test_api_read_index_and_vercel_entrypoint():
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "TruthLens" in response.text
    assert "Core ML" in response.text

    vercel_health = vercel_client.get("/api/health")
    assert vercel_health.status_code == 200
    assert vercel_health.json()["models_loaded"] is True


def test_api_analyze_fake_and_validation():
    fake_text = (
        "SHOCKING LEAK: Secret task force documents expose hidden plan to shut down neighborhood "
        "power grids next week! Anonymous insiders warn mainstream media is hiding the truth! "
        "SHARE THIS IMMEDIATELY!"
    )
    response = client.post("/api/analyze", json={"text": fake_text})
    assert response.status_code == 200
    data = response.json()
    assert data["prediction"] == "FAKE"
    assert data["truth_score"] < 50
    assert "ml_insights" in data

    short_resp = client.post("/api/analyze", json={"text": "Short"})
    assert short_resp.status_code == 422

    blank_resp = client.post("/api/analyze", json={"text": "            "})
    assert blank_resp.status_code == 422


def test_training_pipeline_roundtrip(tmp_path):
    metadata = train_all(models_dir=str(tmp_path))
    assert metadata["llm_integrations"] is False
    assert metadata["tasks"]["credibility"]["test_accuracy"] >= 0.95
    assert metadata["tasks"]["political_bias"]["test_accuracy"] >= 0.95

    reloaded = TruthLensAnalyzer(models_dir=str(tmp_path))
    assert reloaded.models_loaded is True
    out = reloaded.analyze_text(
        "Unconfirmed reports allege a covert agency hid leaked memos from public oversight."
    )
    assert out["prediction"] == "FAKE"
