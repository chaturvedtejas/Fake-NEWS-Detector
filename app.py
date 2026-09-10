from flask import Flask, render_template, request
import joblib
import os
import nltk
nltk.download('stopwords')
from nltk.corpus import stopwords
import string

# Load model and vectorizer
MODEL_PATH = os.path.join('model', 'fake_news_model.pkl')
VECTORIZER_PATH = os.path.join('model', 'tfidf_vectorizer.pkl')
model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

app = Flask(__name__)

# Preprocessing function
def preprocess(text):
    text = text.lower()
    text = ''.join([c for c in text if c not in string.punctuation])
    tokens = text.split()
    tokens = [w for w in tokens if w not in stopwords.words('english')]
    return ' '.join(tokens)

@app.route('/', methods=['GET', 'POST'])
def home():
    result = None
    news_text = ''
    if request.method == 'POST':
        news_text = request.form['news']
        processed = preprocess(news_text)
        vect = vectorizer.transform([processed])
        pred = model.predict(vect)[0]
        result = 'Real' if pred == 1 else 'Fake'
    return render_template('index.html', result=result, news_text=news_text)

if __name__ == '__main__':
    app.run(debug=True) 