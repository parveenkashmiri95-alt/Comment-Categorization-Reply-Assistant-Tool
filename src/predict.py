# src/predict.py
import joblib
import numpy as np
from preprocess_nltk import tokenize_and_lemmatize as preprocess_text

clf = joblib.load("../models/baseline_model.pkl")
vectorizer = joblib.load("../models/vectorizer.pkl")

def predict_single(text):
    clean = preprocess_text(text)
    X = vectorizer.transform([clean])
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(X)[0]
        idx = np.argmax(probs)
        label = clf.classes_[idx]
        confidence = float(probs[idx])
    else:
        label = clf.predict(X)[0]
        confidence = 1.0
    return {"label": label, "confidence": confidence}

if __name__ == "__main__":
    examples = [
        "Amazing animation, great work!",
        "This is trash, you should stop.",
        "Can you make a tutorial on topic X?"
    ]
    for ex in examples:
        print(ex, "=>", predict_single(ex))
