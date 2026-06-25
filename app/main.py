"""
Disease Prediction — FastAPI Inference API
POST /predict  →  predicted condition + confidence
GET  /health   →  model metadata
GET  /classes  →  all 5 disease classes
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, Dict
import os, sys, pickle, json

sys.path.insert(0, os.path.dirname(__file__))
from app.preprocess import DiseasePredictionPreprocessor, clean_text

app = FastAPI(
    title="Disease Prediction API",
    description="Predicts disease from drug review text using Trigram PAC (98.3% accuracy)",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load model on startup ─────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

try:
    with open(os.path.join(MODEL_DIR, "best_model.pkl"), "rb") as f:
        MODEL = pickle.load(f)
    PREP = DiseasePredictionPreprocessor.load(
        os.path.join(MODEL_DIR, "best_preprocessor.pkl")
    )
    with open(os.path.join(MODEL_DIR, "results.json")) as f:
        RESULTS = json.load(f)
    MODEL_LOADED = True
except Exception as e:
    MODEL_LOADED = False
    MODEL_ERROR = str(e)


# ── Schemas ───────────────────────────────────

class PredictRequest(BaseModel):
    review: str = Field(
        ...,
        min_length=10,
        max_length=5000,
        example="I was prescribed sertraline for depression and felt much better after 3 weeks. "
                "Side effects included mild nausea initially but resolved."
    )

class PredictResponse(BaseModel):
    predicted_condition: str
    confidence: Optional[float]
    probabilities: Optional[Dict[str, float]]
    cleaned_review_length: int
    model_used: str


# ── Endpoints ─────────────────────────────────

@app.get("/health")
def health():
    if not MODEL_LOADED:
        raise HTTPException(503, detail=f"Model not loaded: {MODEL_ERROR}")
    best_ngram = "trigram"
    best_model = "PassiveAggressive"
    best_acc = RESULTS.get(best_ngram, {}).get(best_model, {}).get("accuracy", 0.0)
    return {
        "status": "ok",
        "model": best_model,
        "ngram": best_ngram,
        "accuracy": round(best_acc, 4),
        "vocab_size": PREP.vocab_size,
        "classes": list(PREP.classes_),
    }


@app.get("/classes")
def get_classes():
    if not MODEL_LOADED:
        raise HTTPException(503, detail="Model not loaded")
    return {"conditions": list(PREP.classes_), "count": len(PREP.classes_)}


@app.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest):
    if not MODEL_LOADED:
        raise HTTPException(503, detail="Model not loaded. Run train.py first.")

    cleaned = clean_text(body.review)
    if len(cleaned) < 5:
        raise HTTPException(400, detail="Review too short after cleaning.")

    X = PREP.transform_single(body.review)
    pred_idx = MODEL.predict(X)[0]
    predicted = PREP.classes_[pred_idx]

    # PAC doesn't have predict_proba — use decision_function as proxy
    confidence = None
    probas = None
    if hasattr(MODEL, 'decision_function'):
        scores = MODEL.decision_function(X)[0]
        # Softmax over decision scores as confidence proxy
        import numpy as np
        e_scores = np.exp(scores - scores.max())
        softmax = e_scores / e_scores.sum()
        probas = {cls: float(p) for cls, p in zip(PREP.classes_, softmax)}
        confidence = float(softmax[pred_idx])
    elif hasattr(MODEL, 'predict_proba'):
        p = MODEL.predict_proba(X)[0]
        probas = {cls: float(v) for cls, v in zip(PREP.classes_, p)}
        confidence = float(p[pred_idx])

    return PredictResponse(
        predicted_condition=predicted,
        confidence=confidence,
        probabilities=probas,
        cleaned_review_length=len(cleaned.split()),
        model_used="Trigram PassiveAggressiveClassifier",
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
