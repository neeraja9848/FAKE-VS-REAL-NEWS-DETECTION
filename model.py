# model.py
import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# ---------------- Load Dataset ----------------
fake = pd.read_csv("data/Fake.csv")
true = pd.read_csv("data/True.csv")

fake['label'] = 1  # Fake news
true['label'] = 0  # Real news

data = pd.concat([fake, true], axis=0)
data = data.sample(frac=1).reset_index(drop=True)
data = data[['text', 'label']]

# ---------------- Text Cleaning ----------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\W', ' ', text)
    text = re.sub(r'\d', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text

data['text'] = data['text'].apply(clean_text)

# ---------------- Split Data ----------------
X = data['text']
y = data['label']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------- Vectorizer ----------------
vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# ---------------- Train Model ----------------
model = LogisticRegression()
model.fit(X_train_tfidf, y_train)

# ---------------- Prediction Function ----------------
def predict_news(news):
    news = clean_text(news)
    vector = vectorizer.transform([news])
    result = model.predict(vector)
    return "Fake News ❌" if result[0] == 1 else "Real News ✅"

#fake news
#BREAKING: President Trump signs secret executive order that allows him to remain in power indefinitely, sources close to the White House claim.

#real news
#The Clinton campaign said on Monday that a new television advertisement demonstrates its commitment to protecting voting rights and expanding access to the ballot for all Americans.