# src/predict.py

import joblib
import os
import pandas as pd
from preprocess_nltk import preprocess_series

# Load model and vectorizer
model_path = os.path.join(os.getcwd(), "models", "baseline_model.pkl")
vectorizer_path = os.path.join(os.getcwd(), "models", "vectorizer.pkl")

clf = joblib.load(model_path)
vectorizer = joblib.load(vectorizer_path)

print("Model and vectorizer loaded successfully.")

# Ask user for a comment
comment = input("Enter a comment to classify: ")

# Preprocess
cleaned = preprocess_series(pd.Series([comment]))

# Vectorize
X = vectorizer.transform(cleaned)

# Predict
pred = clf.predict(X)[0]

print("\n=== Prediction ===")
print("Category:", pred)
