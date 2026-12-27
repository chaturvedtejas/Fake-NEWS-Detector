# Fake News Detector

Paste a news article and see whether its writing looks like real or fake news. Built with scikit-learn (TF-IDF and logistic regression) and Flask.

![An article marked as real](docs/screenshot.png)

## Results

Tested on 15,558 articles published **after** the training period (July 2017 onwards):

| | Accuracy | Macro F1 |
|---|---|---|
| This model | 93.4% | 0.898 |
| Always answering "real" | 82.7% | |

It wrongly marked 7.6% of real articles as fake, and missed 1.9% of fake ones. `python train.py` prints these numbers and saves them in `metrics.json`.

### Why not 99%?

A simple version of this project scores 98.6%, but that number is misleading:

- 99.8% of the real articles contain the word "Reuters", so the model only had to spot that word.
- 6,252 articles are repeated, so some test articles were also in the training data.
- A random split lets the model see the same news events in training and in testing.

Here, source names, datelines and weekday names are removed, repeats are dropped, and the test uses later articles.

## Run it

```bash
pip install -r requirements.txt
python train.py            # about 20 seconds, creates model.joblib
python app.py              # http://localhost:5000
```

## API

`POST /api/classify` with `{"text": "..."}` returns the label, a score and the words that mattered most:

```json
{"label": "Real", "score": 0.998, "words": ["said", "democratic", "republican"]}
```

Texts under 20 words, or with no known words, return 422 with an explanation.

## Tests

```bash
pip install -r requirements-dev.txt
pytest                     # run python train.py first
```

## Limits

- It judges writing style. It does not check facts, so a well-written lie can look real.
- All real articles come from Reuters, so "real" partly means "written like Reuters".
- The data is US political news from 2015 to 2017. Expect worse results on other topics and years.

## Data

`data/` holds the public "Fake and Real News" dataset from Kaggle: 23,481 fake and 21,417 real articles.
