import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.services.analyzer import TruthLensAnalyzer

app = FastAPI(
    title="TruthLens Core ML API",
    description=(
        "Classical machine learning & NLP API for news credibility classification, "
        "political bias detection, sentiment polarity, and feature-level explainability."
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "app", "models")
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")

analyzer = TruthLensAnalyzer(models_dir=MODELS_DIR)


class AnalysisRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=10,
        max_length=25000,
        description="The article text to analyze (10 to 25,000 characters).",
    )


@app.get("/api/health")
async def health_check():
    return {
        "status": "ok" if analyzer.models_loaded else "degraded",
        "models_loaded": analyzer.models_loaded,
        "pipeline_version": analyzer.model_metadata.get("pipeline_version", "unknown"),
        "llm_integrations": False,
    }


@app.get("/api/model-info")
async def model_info():
    if not analyzer.model_metadata:
        raise HTTPException(status_code=404, detail="Model metadata not available.")
    return analyzer.model_metadata


@app.post("/api/analyze")
async def analyze_text(request: AnalysisRequest):
    if not request.text.strip() or len(request.text.strip()) < 10:
        raise HTTPException(
            status_code=422,
            detail="Article text must contain at least 10 non-whitespace characters.",
        )
    if not analyzer.models_loaded:
        raise HTTPException(
            status_code=503,
            detail="ML models are not loaded on the server.",
        )
    try:
        return analyzer.analyze_text(request.text)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Analysis error: {str(exc)}")


@app.get("/", response_class=HTMLResponse)
async def read_index():
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if not os.path.exists(index_path):
        return HTMLResponse(
            content="<h1>TruthLens Frontend Missing</h1><p>index.html not found in frontend/.</p>",
            status_code=404,
        )
    with open(index_path, "r", encoding="utf-8") as f:
        return f.read()


if os.path.exists(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
