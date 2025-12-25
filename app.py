from flask import Flask, render_template, request, redirect, url_for
import os
import pandas as pd
from model.preprocessing import preprocess_data
from model.embedding import generate_embeddings
from model.train import train_model, predict_link

app = Flask(__name__)
UPLOAD_FOLDER = 'data'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/', methods=['GET', 'POST'])
def index():
    result = None

    if request.method == 'POST':
        file = request.files['file']
        if file:
            filepath = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(filepath)

            df = pd.read_csv(filepath)
            G, labels = preprocess_data(df)
            embeddings = generate_embeddings(G)
            clf, X_test, y_test = train_model(embeddings, labels)

            result = f"Model trained successfully. Accuracy: {clf.score(X_test, y_test):.2f}"

    return render_template('index.html', result=result)

@app.route('/predict', methods=['POST'])
def predict():
    node1 = request.form['node1']
    node2 = request.form['node2']

    try:
        pred = predict_link(node1, node2)
        result = f"Prediction for link between '{node1}' and '{node2}': {'Exists' if pred == 1 else 'Does not exist'}"
    except Exception as e:
        result = f"Error: {e}"

    return render_template('index.html', result=result)

if __name__ == '__main__':
    app.run(debug=True)
