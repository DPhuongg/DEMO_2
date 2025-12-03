import torch
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer, AutoModel
from joblib import load
from tqdm import tqdm


class HybridPhoBERTClassifier:
    def __init__(self, method='tfidf', tfidf_features=5000, w2v_size=200, phobert_from_scratch=False):
        self.method = method
        self.phobert_extractor = PhoBERTFeatureExtractor(from_scratch=phobert_from_scratch)

        if method == 'tfidf':
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=tfidf_features,
                ngram_range=(1, 3),
                lowercase=True,
                stop_words=None
            )

    def predict(self, texts):
        phobert_features = self.phobert_extractor.extract_features(texts)
        if self.method == 'tfidf':
            text_features = self.tfidf_vectorizer.transform(texts).toarray()
        combined_features = np.hstack([phobert_features, text_features])
        combined_features_scaled = self.feature_scaler.transform(combined_features)
        predictions = self.classifier.predict(combined_features_scaled)
        probabilities = self.classifier.predict_proba(combined_features_scaled)
        return predictions, probabilities

class PhoBERTFeatureExtractor:
    def __init__(self, model_name='vinai/phobert-base', layer=-2):
        from transformers import AutoTokenizer, AutoModel
        import torch

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        self.layer = layer

    def extract_features(self, texts, batch_size=16):
        import torch
        import numpy as np

        all_features = []
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            inputs = self.tokenizer(batch_texts, return_tensors="pt", truncation=True,
                                    padding=True, max_length=256)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = self.model(**inputs, output_hidden_states=True)
                hidden_states = outputs.hidden_states[self.layer]
                pooled = torch.mean(hidden_states, dim=1)
                all_features.extend(pooled.cpu().numpy())
        return np.array(all_features)
