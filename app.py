from flask import Flask, render_template, request, jsonify
import requests
import json
import numpy as np

app = Flask(__name__)

import pickle 
with open("model_test.pkl","rb") as f:
    model=pickle.load(f)
with open("encoder.pkl","rb") as f:
    encoder=pickle.load(f)
    
with open("dataset/ideal.json", "r") as f:
    crop_info = json.load(f)
    
weather_api="ccfb0161da3049bdd4dbbe98986f6ed7"

def get_weather(city):
    url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={weather_api}&units=metric"
    res = requests.get(url)
    data = res.json()
    
    if res.status_code != 200:
        raise Exception(data.get("message", "Failed to get weather data"))

    temperature = data["main"]["temp"]
    humidity = data["main"]["humidity"]
    
    # Rainfall data (optional, may be missing)
    # rainfall = data.get("rain", {}).get("1h", 153.0)  # default to 0.0 if not available
    rainfall= 260.0

    return temperature, humidity, rainfall
    
# Dummy logic to suggest crop based on simple conditions
# def predict_crop(nitrogen, phosphorus, potassium,temperature,humidity, ph,rainfall):
#     pred=model.predict([[nitrogen, phosphorus, potassium,temperature,humidity, ph,rainfall]])
#     label=encoder.inverse_transform(pred)
#     return label[0]
def predict_crop(nitrogen, phosphorus, potassium,
                 temperature, humidity, ph, rainfall):

    input_data = [[
        nitrogen,
        phosphorus,
        potassium,
        temperature,
        humidity,
        ph,
        rainfall
    ]]

    probs = model.predict_proba(input_data)[0]

    top3_idx = np.argsort(probs)[-3:][::-1]

    results = []

    user_values = {
        "N": nitrogen,
        "P": phosphorus,
        "K": potassium,
        "temperature": temperature,
        "humidity": humidity,
        "ph": ph,
        "rainfall": rainfall
    }

    for idx in top3_idx:

        crop_name = encoder.inverse_transform([idx])[0]

        confidence = round(probs[idx] * 100, 2)

        ideal = crop_info.get(crop_name, {})

        differences = {}

        for key, value in user_values.items():
            ideal_value = ideal.get(key, 0)

            differences[key] = {
                "user": value,
                "ideal": ideal_value,
                "difference": round(value - ideal_value, 2)
            }

        results.append({
            "crop": crop_name,
            "confidence": confidence,
            "description": ideal.get("description", "No description available"),
            "differences": differences
        })

    return results


@app.route('/', methods=['GET', 'POST'])
def index():
    predictions = []
    if request.method == 'POST':
        city = request.form['city']
        nitrogen = float(request.form['nitrogen'])
        phosphorus = float(request.form['phosphorus'])
        potassium = float(request.form['potassium'])
        ph = float(request.form['ph'])
        # temperature, humidity, rainfall = get_weather(city)
        temperature=float(request.form['temperature'])
        humidity=float(request.form['humidity'])
        rainfall=float(request.form['rainfall'])

        predictions = predict_crop(
            nitrogen,
            phosphorus,
            potassium,
            temperature,
            humidity,
            ph,
            rainfall
        )

    return render_template(
        'index.html',
        predictions=predictions
    )

@app.route('/api/data', methods=['POST'])
def receive_data():
    try:
        data = request.get_json()
        nitrogen = data['nitrogen']
        phosphorus = data['phosphorus']
        potassium = data['potassium']
        ph = data['ph']
        humidity = data['moisture']
        city = data.get('city', 'Delhi')
        temperature = data.get('temperature', 25.0)  
        humidity = data.get('humidity', 80.0)
        rainfall = data.get('rainfall', 160.0)

    # Get live weather data
        # temperature, humidity, rainfall = get_weather(city)

    # Predict crop
        predictions = predict_crop(
            nitrogen,
            phosphorus,
            potassium,
            temperature,
            humidity,
            ph,
            rainfall
        )

        print("Predictions:", predictions)

        return jsonify({
            "top_predictions": predictions
        })

    except Exception as e:
        print("Error:", str(e))
        return jsonify({"error": str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)
