# src/train_baseline.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import os
from preprocess_nltk import preprocess_series

# Load dataset
df = pd.read_csv("../data/sample_comments.csv")
df['clean'] = preprocess_series(df['comment'])

X = df['clean']
y = df['label']

# train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42, 
    stratify=y
)

# vectorize
vectorizer = TfidfVectorizer(ngram_range=(1,2), max_df=0.9)
Xtr = vectorizer.fit_transform(X_train)
Xte = vectorizer.transform(X_test)

# classifier
clf = LogisticRegression(max_iter=1000, class_weight='balanced')
clf.fit(Xtr, y_train)

# evaluate
y_pred = clf.predict(Xte)
print("=== Classification report ===")
print(classification_report(y_test, y_pred))
print("=== Confusion matrix ===")
print(confusion_matrix(y_test, y_pred))

# ==========================
# SAVE MODEL + VECTORIZER
# ==========================

# Create absolute save paths
model_path = os.path.join(os.getcwd(), "models", "baseline_model.pkl")
vectorizer_path = os.path.join(os.getcwd(), "models", "vectorizer.pkl")

# Save classifier
joblib.dump(clf, model_path)
print("Model saved at:", model_path)

# Save vectorizer
joblib.dump(vectorizer, vectorizer_path)
print("Vectorizer saved at:", vectorizer_path)
