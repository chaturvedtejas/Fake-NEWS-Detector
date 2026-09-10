import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib
import os
import nltk
nltk.download('stopwords')
from nltk.corpus import stopwords
import string

# Create model directory if not exists
os.makedirs('model', exist_ok=True)

# Load and merge Fake and True news datasets
fake_path = 'Fake.csv'
true_path = 'True.csv'

if not (os.path.exists(fake_path) and os.path.exists(true_path)):
    raise FileNotFoundError('Fake.csv and/or True.csv not found. Please download and unzip the Kaggle dataset in the project directory.')

fake_df = pd.read_csv(fake_path)
true_df = pd.read_csv(true_path)

fake_df['label'] = 0  # Fake
true_df['label'] = 1  # Real

# Use only the 'text' column for simplicity
fake_df = fake_df[['text', 'label']]
true_df = true_df[['text', 'label']]

# Combine and shuffle
df = pd.concat([fake_df, true_df], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Preprocessing function
def preprocess(text):
    text = str(text).lower()
    text = ''.join([c for c in text if c not in string.punctuation])
    tokens = text.split()
    tokens = [w for w in tokens if w not in stopwords.words('english')]
    return ' '.join(tokens)

df['text'] = df['text'].apply(preprocess)

X = df['text']
y = df['label']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# TF-IDF Vectorizer
vectorizer = TfidfVectorizer(max_features=5000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Logistic Regression Model
model = LogisticRegression(max_iter=200)
model.fit(X_train_tfidf, y_train)

# Evaluate
y_pred = model.predict(X_test_tfidf)
acc = accuracy_score(y_test, y_pred)
print(f"Validation Accuracy: {acc:.2f}")

# Save model and vectorizer
joblib.dump(model, 'model/fake_news_model.pkl')
joblib.dump(vectorizer, 'model/tfidf_vectorizer.pkl')
print("Model and vectorizer saved in 'model/' directory.") 