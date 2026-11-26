"""Notebook 05's tone measure: a three-way sentiment classifier, scored as P(positive) - P(negative).
Notebook 05 steers tone with it; notebook 06 scores clamped features with it."""

import numpy as np
from transformers import pipeline

CLASSIFIER = "cardiffnlp/twitter-roberta-base-sentiment-latest"  # RoBERTa trained on tweets


def tone_classifier(device):
    """A function that scores [texts] as P(positive) - P(negative), from -1 to +1, one score per text."""
    sentiment = pipeline("sentiment-analysis", model=CLASSIFIER, device=device, top_k=None)

    def tone(texts):
        scores = []
        for result in sentiment(list(texts), truncation=True):
            p = {r["label"].lower(): r["score"] for r in result}
            scores.append(p["positive"] - p["negative"])
        return np.array(scores)

    return tone
