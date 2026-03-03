from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib

app = Flask(__name__)
CORS(app)

model = joblib.load("flood_model.pkl")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    distance = float(data["distance"])
    rainfall = float(data["rainfall"])
    elevation = float(data["elevation"])

    prediction = model.predict([[distance, rainfall, elevation]])[0]
    probability = model.predict_proba([[distance, rainfall, elevation]])[0][1]

    if prediction == 1:
        risk = "High Flood Risk"
        color = "red"
    else:
        risk = "Low Flood Risk"
        color = "green"

    return jsonify({
        "prediction": int(prediction),
        "probability": float(probability),
        "risk": risk,
        "color": color
    })

if __name__ == "__main__":
    app.run(debug=True)