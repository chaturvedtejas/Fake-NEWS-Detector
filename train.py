"""Train the detector and measure it on articles published after the training period."""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline

from textclean import clean

ROOT = Path(__file__).parent
TEST_FROM = "2017-07-01"
MIN_WORDS = 20


def load():
    fake = pd.read_csv(ROOT / "data/Fake.csv").assign(real=0)
    real = pd.read_csv(ROOT / "data/True.csv").assign(real=1)
    news = pd.concat([fake, real], ignore_index=True)
    news["clean"] = news["text"].map(clean)
    news["date"] = pd.to_datetime(news["date"].str.strip(), format="mixed", errors="coerce")
    news = news[news["clean"].str.split().str.len() >= MIN_WORDS]
    # The same article often appears more than once. Copies must not end up in both train and test.
    return news.drop_duplicates("clean").dropna(subset=["date"])


def build_model():
    # Settings were chosen on articles from January to June 2017, before looking at the test period.
    return make_pipeline(
        TfidfVectorizer(stop_words="english", max_features=50_000, min_df=5, sublinear_tf=True),
        LogisticRegression(C=10, class_weight="balanced", max_iter=1000),
    )


def main():
    news = load()
    train, test = news[news["date"] < TEST_FROM], news[news["date"] >= TEST_FROM]
    model = build_model().fit(train["clean"], train["real"])
    guess = model.predict(test["clean"])
    metrics = {
        "train_articles": len(train),
        "test_articles": len(test),
        "test_from": TEST_FROM,
        "accuracy": round(accuracy_score(test["real"], guess), 4),
        "macro_f1": round(f1_score(test["real"], guess, average="macro"), 4),
        "always_real_accuracy": round(float(test["real"].mean()), 4),
        "confusion_matrix": {"rows": ["fake", "real"], "values": confusion_matrix(test["real"], guess).tolist()},
    }
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    joblib.dump(model, ROOT / "model.joblib", compress=3)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
