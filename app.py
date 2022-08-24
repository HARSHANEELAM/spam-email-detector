"""
Spam Email Detector — Flask Web App
Run with: python app.py
"""

from flask import Flask, render_template, request, jsonify
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download("stopwords", quiet=True)

app = Flask(__name__)

STOPWORDS = set(stopwords.words("english"))
stemmer   = PorterStemmer()

try:
    with open("models/spam_pipeline.pkl", "rb") as f:
        pipeline = pickle.load(f)
    MODEL_LOADED = True
    print("✅ Model loaded successfully")
except Exception as e:
    print(f"⚠️  Model not loaded: {e}. Run src/train.py first.")
    MODEL_LOADED = False


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " url ", text)
    text = re.sub(r"\d+", " num ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [stemmer.stem(w) for w in text.split()
              if w not in STOPWORDS and len(w) > 2]
    return " ".join(tokens)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if not MODEL_LOADED:
        return jsonify({"error": "Model not loaded. Run src/train.py first."}), 500
    try:
        data = request.get_json() if request.is_json else request.form.to_dict()
        text = data.get("text", "").strip()

        if not text:
            return jsonify({"error": "No text provided"}), 400

        clean = clean_text(text)
        prediction = pipeline.predict([clean])[0]

        probability = None
        if hasattr(pipeline.named_steps["clf"], "predict_proba"):
            probability = float(pipeline.predict_proba([clean])[0][1])
        elif hasattr(pipeline.named_steps["clf"], "decision_function"):
            score = pipeline.decision_function([clean])[0]
            probability = float(1 / (1 + (2.718281828 ** -score)))

        return jsonify({
            "prediction" : int(prediction),
            "label"      : "SPAM" if prediction == 1 else "HAM",
            "is_spam"    : bool(prediction == 1),
            "probability": round(probability, 4) if probability else None,
            "confidence" : f"{probability*100:.1f}%" if probability else "N/A",
            "word_count" : len(text.split()),
            "status"     : "success"
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": MODEL_LOADED})


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
