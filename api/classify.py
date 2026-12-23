from collections import Counter
from http.server import BaseHTTPRequestHandler
import json
import math
import os
import re

_MODEL_CACHE = None
_TOKEN_PATTERN = re.compile(r"(?u)\b[a-z0-9_]{2,}\b")


def load_model():
    """Load exported TF-IDF and Logistic Regression parameters once per warm instance."""
    global _MODEL_CACHE
    if _MODEL_CACHE is None:
        params_path = os.path.join(os.path.dirname(__file__), "spam_params.json")
        with open(params_path, "r", encoding="utf-8") as fh:
            _MODEL_CACHE = json.load(fh)
    return _MODEL_CACHE


def classify_text(text: str) -> dict:
    """Compute L2-normalized TF-IDF vector and Logistic Regression probability."""
    model = load_model()
    vocab = model["vocab"]
    idf_weights = model["idf_weights"]
    coefficients = model["coefficients"]
    bias = model["bias"]

    tokens = _TOKEN_PATTERN.findall(text.lower())
    term_counts = Counter(tokens)

    tfidf_vec = {}
    for word, count in term_counts.items():
        idx = vocab.get(word)
        if idx is not None:
            tfidf_vec[idx] = count * idf_weights[idx]

    norm = math.sqrt(sum(val * val for val in tfidf_vec.values()))
    logit = bias
    if norm > 0.0:
        for idx, val in tfidf_vec.items():
            logit += coefficients[idx] * (val / norm)

    clamped_logit = max(-500.0, min(500.0, logit))
    spam_prob = 1.0 / (1.0 + math.exp(-clamped_logit))
    ham_prob = 1.0 - spam_prob
    is_spam = spam_prob >= 0.5
    confidence = spam_prob if is_spam else ham_prob

    return {
        "label": "SPAM" if is_spam else "HAM",
        "is_spam": is_spam,
        "confidence": round(confidence * 100.0, 2),
        "spam_probability": round(spam_prob * 100.0, 2),
        "ham_probability": round(ham_prob * 100.0, 2),
        "matched_tokens": len(tfidf_vec),
        "word_count": len(tokens),
    }


class handler(BaseHTTPRequestHandler):
    def _send_json(self, status_code: int, payload: dict):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        self._send_json(
            200,
            {
                "service": "SpamShield AI Serverless Classifier",
                "status": "online",
                "usage": 'Send HTTP POST with JSON body {"message": "your email or sms text"}',
            },
        )

    def do_POST(self):
        try:
            content_length = int(self.headers.get("Content-Length", 0))
            if content_length <= 0:
                self._send_json(400, {"error": "Request body is required."})
                return

            raw_body = self.rfile.read(content_length).decode("utf-8")
            data = json.loads(raw_body)
        except (ValueError, UnicodeDecodeError):
            self._send_json(400, {"error": "Invalid JSON payload."})
            return

        message = data.get("message", "")
        if not isinstance(message, str) or not message.strip():
            self._send_json(400, {"error": "Please provide a non-empty 'message' string."})
            return

        if len(message) > 5000:
            self._send_json(400, {"error": "Message exceeds the 5,000-character limit."})
            return

        result = classify_text(message.strip())
        self._send_json(200, result)
