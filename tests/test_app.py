import json
from pathlib import Path

import pytest

import app as web
import train
from textclean import clean

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def news():
    return train.load()


@pytest.fixture
def client():
    return web.app.test_client()


def test_cleaning_removes_giveaways():
    assert clean("WASHINGTON (Reuters) - The senate voted on Tuesday") == "the senate voted on"
    assert clean("Big claim https://t.co/x @user Featured image via Getty") == "big claim"
    assert clean("It’s John's plan") == "it john plan"


def test_no_article_is_in_both_training_and_test(news):
    old, new = news[news["date"] < train.TEST_FROM], news[news["date"] >= train.TEST_FROM]
    assert not set(old["clean"]) & set(new["clean"])
    assert not news["clean"].str.contains("reuters").any()


def test_saved_metrics_are_reproduced(news):
    test = news[news["date"] >= train.TEST_FROM]
    accuracy = (web.model.predict(test["clean"]) == test["real"]).mean()
    saved = json.loads((ROOT / "metrics.json").read_text())
    assert accuracy == pytest.approx(saved["accuracy"], abs=0.005)
    assert saved["accuracy"] > saved["always_real_accuracy"] + 0.05


def test_api(client, news):
    row = news[news["date"] >= train.TEST_FROM].iloc[0]
    reply = client.post("/api/classify", json={"text": row["text"]})
    assert reply.status_code == 200
    assert set(reply.get_json()) == {"label", "score", "words"}


@pytest.mark.parametrize("body,status", [
    (None, 400), ([], 400), ({"text": 5}, 400), ({"text": "too short"}, 422), ({"text": "नमस्ते " * 50}, 422),
    ({"text": "zzqx wwvk " * 20}, 422),
])
def test_bad_requests(client, body, status):
    assert client.post("/api/classify", json=body).status_code == status


def test_page_escapes_input(client):
    page = client.post("/", data={"news": "<script>alert(1)</script>"}).get_data(as_text=True)
    assert "<script>alert" not in page
