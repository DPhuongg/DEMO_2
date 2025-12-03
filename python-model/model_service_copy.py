from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from joblib import load
import torch

from hybrid_model import (
    HybridPhoBERTClassifier,
    PhoBERTFeatureExtractor,
)
import sys
sys.modules['__main__'].HybridPhoBERTClassifier = HybridPhoBERTClassifier
sys.modules['__main__'].PhoBERTFeatureExtractor = PhoBERTFeatureExtractor

app = FastAPI()

hybrid_path = r"E:\PTIT\A_DOAN_FINAL\MODEL\phobert_tfidf_cpu\phobert_tfidf.joblib"
model_A = load(hybrid_path)   # object HybridPhoBERTClassifier đã lưu


path_B = r"E:\PTIT\A_DOAN_FINAL\MODEL\phobert_123"

tokenizer_B = AutoTokenizer.from_pretrained(path_B)
model_B = AutoModelForSequenceClassification.from_pretrained(path_B)


class Req(BaseModel):
    text: str


def predict_hybrid(model, text):
    preds, probs = model.predict([text])
    real = probs[0][0]   # nhãn 0
    fake = probs[0][1]   # nhãn 1
    return [real, fake]


def predict_phobert(model, tokenizer, text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=256
    )
    with torch.no_grad():
        logits = model(**inputs).logits

    probs = torch.softmax(logits, dim=1)[0]

    real = probs[0].item()
    fake = probs[1].item()
    return [real, fake]


@app.post("/predict")
def handle(req: Req):

    text = req.text.strip()

    # Predict A = Hybrid Model
    probA = predict_hybrid(model_A, text)

    # Predict B = PhoBERT HuggingFace
    probB = predict_phobert(model_B, tokenizer_B, text)

    # Soft voting
    final_prob = [
        (probA[0] + probB[0]) / 2,
        (probA[1] + probB[1]) / 2
    ]

    idx = final_prob.index(max(final_prob))
    final_label = "REAL" if idx == 0 else "FAKE"
    final_conf = final_prob[idx]

    # UNCERTAIN logic
    diff = abs(probA[0] - probB[0])
    if diff > 0.35 or final_conf < 0.60:
        final_label = "UNCERTAIN"

    return {
        "final_label": final_label,
        "final_confidence": final_conf,
        "models_used": [
            {"model": "HybridPhoBERT_TFIDF", "prob": probA},
            {"model": "PhoBERT_123", "prob": probB}
        ],
        "final_prob": final_prob,
        "explain": ""
    }
