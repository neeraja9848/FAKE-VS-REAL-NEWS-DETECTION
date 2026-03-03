# app.py
from flask import Flask, render_template, request
from model import predict_news  # Import your ML function

app = Flask(__name__)

# Home page
@app.route('/')
def home():
    return render_template('index.html')

# Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    news = request.form['news']  # Get text from textarea
    prediction = predict_news(news)  # Call your ML model
    return render_template('index.html', prediction=prediction, news=news)

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0")
