from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from .preprocessing import clean_text

class NearestEmotionHint:
    """Nearest-text lookup over real comment-level emotion annotations; not an emotion classifier."""
    def __init__(self, real_df):
        self.texts = real_df["text"].astype(str).tolist()
        self.emotions = real_df["emotion"].astype(str).tolist()
        self.vectorizer = TfidfVectorizer(
            preprocessor=clean_text, analyzer="word", ngram_range=(1, 2)
        )
        self.matrix = self.vectorizer.fit_transform(self.texts)

    def predict(self, text):
        query = self.vectorizer.transform([text])
        scores = cosine_similarity(query, self.matrix).ravel()
        if len(scores) == 0 or scores.max() <= 0:
            return {"emotion": "No close match", "similarity": 0.0, "matched_text": ""}
        idx = int(scores.argmax())
        return {
            "emotion": self.emotions[idx],
            "similarity": float(scores[idx]),
            "matched_text": self.texts[idx]
        }
