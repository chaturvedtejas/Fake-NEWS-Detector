"""Web page and API for the fake news detector."""
import json
from pathlib import Path

import joblib
from flask import Flask, jsonify, render_template, request

from textclean import clean

ROOT = Path(__file__).parent
MIN_WORDS = 20

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200_000
if not (ROOT / "model.joblib").exists():
    raise SystemExit("There is no trained model yet. Run: python train.py")
model = joblib.load(ROOT / "model.joblib")
metrics = json.loads((ROOT / "metrics.json").read_text())


def classify(text):
    """Return a label, a score and the words that mattered most, or an error message."""
    words = clean(text)
    if len(words.split()) < MIN_WORDS:
        return {"error": f"Please paste at least {MIN_WORDS} words. Short texts can't be judged."}
    vectorizer, classifier = model[0], model[-1]
    row = vectorizer.transform([words])
    if row.nnz == 0:
        return {"error": "None of these words were seen in training. The detector only knows English news."}
    real = classifier.predict_proba(row)[0, 1]
    label = "Real" if real >= 0.5 else "Fake"
    names = vectorizer.get_feature_names_out()
    pulls = [(names[i], row[0, i] * classifier.coef_[0, i]) for i in row.indices]
    pulls.sort(key=lambda pull: -pull[1] if label == "Real" else pull[1])
    return {"label": label, "score": round(float(max(real, 1 - real)), 3), "words": [name for name, _ in pulls[:6]]}


@app.route("/", methods=["GET", "POST"])
def home():
    text = request.form.get("news", "")
    result = classify(text) if request.method == "POST" else None
    return render_template("index.html", result=result, news_text=text, metrics=metrics)


@app.post("/api/classify")
def api_classify():
    body = request.get_json(silent=True)
    text = body.get("text") if isinstance(body, dict) else None
    if not isinstance(text, str):
        return jsonify(error="Send JSON with a 'text' field."), 400
    result = classify(text)
    return jsonify(result), 422 if "error" in result else 200


if __name__ == "__main__":
    app.run()
