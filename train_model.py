"""
Assignment 3: Email & SMS Spam Classifier Training Script (Google Colab / Python)
Student: Muhammad Umair Ul Hassan (FA23-BCE-024)
Course: Artificial Intelligence | Instructor: Engineer Qazi Zia
Dataset: UCI SMS Spam Collection (5,572+ labeled messages)
"""

import io
import json
import urllib.request
import zipfile
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

DATASET_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"


def main():
    print("Downloading UCI SMS Spam Collection dataset...")
    raw_bytes = urllib.request.urlopen(DATASET_URL).read()
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as archive:
        df = pd.read_csv(
            archive.open("SMSSpamCollection"),
            sep="\t",
            names=["label", "text"],
            quoting=3,
        )

    print(f"Dataset Shape: {df.shape}")
    print(df["label"].value_counts())

    df["target"] = df["label"].map({"ham": 0, "spam": 1})

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["target"],
        test_size=0.20,
        random_state=42,
        stratify=df["target"],
    )

    vectorizer = TfidfVectorizer(
        min_df=2,
        stop_words="english",
        lowercase=True,
        token_pattern=r"(?u)\b[a-z0-9_]{2,}\b",
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    model = LogisticRegression(C=4.0, max_iter=1000)
    model.fit(X_train_tfidf, y_train)

    y_pred = model.predict(X_test_tfidf)
    acc = accuracy_score(y_test, y_pred) * 100
    print(f"\nModel Test Accuracy: {acc:.2f}%")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["HAM", "SPAM"]))

    # Save traditional joblib artifacts (Assignment 3)
    joblib.dump(model, "spam_logreg_model.pkl")
    joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

    # Export lightweight pure-JSON parameters for serverless deployment (Assignment 4)
    params = {
        "vocab": {word: int(idx) for word, idx in vectorizer.vocabulary_.items()},
        "idf_weights": [round(float(w), 6) for w in vectorizer.idf_],
        "coefficients": [round(float(c), 6) for c in model.coef_[0]],
        "bias": round(float(model.intercept_[0]), 6),
    }
    with open("api/spam_params.json", "w", encoding="utf-8") as fh:
        json.dump(params, fh)
    print("Exported model artifacts and api/spam_params.json successfully.")


if __name__ == "__main__":
    main()
