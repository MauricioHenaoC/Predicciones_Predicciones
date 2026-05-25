import warnings
warnings.filterwarnings('ignore')

import os
import pandas as pd
from flask import Flask, request, jsonify
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.ensemble import RandomForestClassifier

GENRE_COLS = [
    'p_Action', 'p_Adventure', 'p_Animation', 'p_Biography', 'p_Comedy',
    'p_Crime', 'p_Documentary', 'p_Drama', 'p_Family', 'p_Fantasy',
    'p_Film-Noir', 'p_History', 'p_Horror', 'p_Music', 'p_Musical',
    'p_Mystery', 'p_News', 'p_Romance', 'p_Sci-Fi', 'p_Short', 'p_Sport',
    'p_Thriller', 'p_War', 'p_Western'
]

app = Flask(__name__)

vect = None
clf = None
mlb = None


def train_model():
    global vect, clf, mlb
    print("Descargando datos de entrenamiento...")
    data = pd.read_csv(
        'https://github.com/albahnsen/MIAD_ML_and_NLP/raw/main/datasets/dataTraining.zip',
        encoding='UTF-8',
        index_col=0,
    )

    print("Vectorizando texto...")
    vect = CountVectorizer(max_features=1000)
    X = vect.fit_transform(data['plot'])

    print("Codificando géneros...")
    data['genres'] = data['genres'].map(lambda x: eval(x))
    mlb = MultiLabelBinarizer()
    y = mlb.fit_transform(data['genres'])

    print("Entrenando RandomForest (puede tardar 1-3 min)...")
    clf = OneVsRestClassifier(
        RandomForestClassifier(
            n_jobs=-1, n_estimators=100, max_depth=10, random_state=42
        )
    )
    clf.fit(X, y)
    print("Modelo entrenado.")


@app.route('/', methods=['GET'])
def home():
    return jsonify({
        'status': 'ok',
        'message': 'API de predicción de géneros de películas',
        'endpoints': {
            'POST /predict': 'body JSON: {"plot": "texto de la sinopsis"}',
            'GET /health': 'estado del modelo',
        },
    })


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'model_loaded': clf is not None})


@app.route('/predict', methods=['POST', 'GET'])
def predict():
    if clf is None:
        return jsonify({'error': 'modelo no cargado'}), 503

    if request.method == 'POST':
        payload = request.get_json(silent=True) or {}
        plot = payload.get('plot', '')
    else:
        plot = request.args.get('plot', '')

    if not plot:
        return jsonify({'error': 'falta el campo "plot"'}), 400

    X = vect.transform([plot])
    probs = clf.predict_proba(X)[0]
    result = {col: float(p) for col, p in zip(GENRE_COLS, probs)}
    return jsonify({'plot': plot, 'predicciones': result})


if __name__ == '__main__':
    train_model()
    port = int(os.environ.get('PORT', 5000))
    print(f"Iniciando API en http://0.0.0.0:{port}")
    app.run(host='0.0.0.0', port=port, debug=False)
