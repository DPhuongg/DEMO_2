from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch

app = FastAPI()

path_A = r"E:\PTIT\A_DOAN_FINAL\MODEL\phobert-150"
path_B = r"E:\PTIT\A_DOAN_FINAL\MODEL\phobert_123"

tokenizer_A = AutoTokenizer.from_pretrained(path_A)
model_A = AutoModelForSequenceClassification.from_pretrained(path_A)

tokenizer_B = AutoTokenizer.from_pretrained(path_B)
model_B = AutoModelForSequenceClassification.from_pretrained(path_B)


class Req(BaseModel):
    text: str


def predict_prob(model, tokenizer, text):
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

    real_prob = probs[0].item()
    fake_prob = probs[1].item()

    return [real_prob, fake_prob]


@app.post("/predict")
def handle(req: Req):
    text = req.text.strip()

    probA = predict_prob(model_A, tokenizer_A, text)
    probB = predict_prob(model_B, tokenizer_B, text)

    final_prob = [
        (probA[0] + probB[0]) / 2,
        (probA[1] + probB[1]) / 2
    ]

    idx = final_prob.index(max(final_prob))
    final_label = "REAL" if idx == 0 else "FAKE"
    final_conf = final_prob[idx]

    diff = abs(probA[0] - probB[0])
    if diff > 0.35 or final_conf < 0.60:
        final_label = "UNCERTAIN"

    return {
        "final_label": final_label,
        "final_confidence": final_conf,
        "models_used": [
            {"model": "A", "prob": probA},
            {"model": "B", "prob": probB}
        ],
        "final_prob": final_prob,
        "explain": ""
    }
