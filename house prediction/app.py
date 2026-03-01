from flask import Flask, render_template, request
import numpy as np
import pandas as pd
import pickle

app = Flask(__name__)

# Load model, scaler, and city encoder
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
city_encoder = pickle.load(open("city_encoder.pkl", "rb"))

# Numeric feature list
numeric_features = ['sqft_living', 'sqft_lot', 'floors', 'bedrooms', 'bathrooms', 'area']

@app.route('/')
def home():
    # Show all available cities in dropdown
    all_cities = list(city_encoder.categories_[0])
    return render_template('index.html', cities=all_cities)

@app.route('/predict', methods=['POST'])
def predict():
    # Get numeric inputs
    living = float(request.form['living'])
    lot = float(request.form['lot'])
    floors = float(request.form['floors'])
    bedrooms = int(request.form['bedrooms'])
    bathrooms = float(request.form['bathrooms'])
    area = float(request.form['area'])

    # Get selected city
    city = request.form['city']

    # Encode city → one-hot
    city_encoded = city_encoder.transform([[city]])  # shape: (1, N)

    # Create numeric dataframe
    numeric_df = pd.DataFrame([[living, lot, floors, bedrooms, bathrooms, area]],
                              columns=numeric_features)

    # Combine numeric + city one-hot
    final_input = np.concatenate((numeric_df.values, city_encoded), axis=1)

    # Scale final input
    final_scaled = scaler.transform(final_input)

    # Predict
    prediction = model.predict(final_scaled)[0]

    return render_template(
        'index.html',
        result=f"Predicted House Price: ${prediction:,.2f}",
        cities=list(city_encoder.categories_[0])
    )

if __name__ == "__main__":
    app.run(debug=True)
