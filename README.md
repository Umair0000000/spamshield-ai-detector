# SpamShield AI — Serverless Email & SMS Spam Detector

**Student:** Muhammad Umair Ul Hassan (`FA23-BCE-024`)  
**Course:** Artificial Intelligence  
**Instructor:** Engineer Qazi Zia  
**Program:** BS Computer Engineering, COMSATS University Islamabad (Attock Campus)

## Overview

This repository implements Assignments 3 & 4 based on the [freeCodeCamp Serverless Spam Classifier](https://www.freecodecamp.org/news/deploying-serverless-spam-classifier/) architecture using a zero-cost **GitHub + Vercel Python Serverless** stack:

- **Model Training (`train_model.py`):** TF-IDF Vectorization (`min_df=2`, English stop words) + L2-regularized Logistic Regression (`C=4.0`) trained on the **UCI SMS Spam Collection** (5,574 messages, 80/20 stratified split) achieving **98.03% test accuracy**.
- **Exported Parameters (`api/spam_params.json`):** Compact 104 KB JSON artifact storing vocabulary, IDF weights, coefficients, and bias — eliminating heavy scientific dependencies in serverless cold starts.
- **Serverless API (`api/classify.py`):** Pure Python HTTP handler supporting `POST /api/classify`, `GET /api/classify`, and CORS preflight (`OPTIONS`).
- **Web Interface (`index.html`):** Responsive dark-themed UI with sample test messages, live probability bar, confidence metrics, and session history.

## API Usage

```bash
curl -X POST https://<your-vercel-domain>/api/classify \
  -H "Content-Type: application/json" \
  -d '{"message": "CONGRATULATIONS! You have won a FREE cash prize!"}'
```
