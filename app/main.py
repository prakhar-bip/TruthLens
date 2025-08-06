import os
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from app.services.analyzer import TruthLensAnalyzer

app = FastAPI(
    title="TruthLens API",
    description="Machine learning API for news credibility and political bias analysis.",
    version="1.0.0"
)

# Enable CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Determine paths relative to workspace root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "app", "models")
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")

# Initialize Analyzer
analyzer = TruthLensAnalyzer(models_dir=MODELS_DIR)

class AnalysisRequest(BaseModel):
    text: str = Field(..., min_length=10, description="The article text to analyze")

@app.post("/api/analyze")
async def analyze_text(request: AnalysisRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
    try:
        results = analyzer.analyze_text(request.text)
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis error: {str(e)}")

@app.get("/", response_class=HTMLResponse)
async def read_index():
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if not os.path.exists(index_path):
        # Create a basic directory structure warning if index.html is missing
        return HTMLResponse(
            content="<h1>TruthLens Frontend Missing</h1><p>Please build/place index.html in the frontend/ directory.</p>",
            status_code=404
        )
    with open(index_path, "r", encoding="utf-8") as f:
        return f.read()

# Mount frontend directory for static assets (like css/js if they are split out later)
if os.path.exists(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
