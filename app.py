from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load the trained model
model = joblib.load("car_price_model.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    # Get values from the form
    company = request.form["company"]
    year = int(request.form["year"])
    km_driven = float(request.form["km_driven"])
    fuel = request.form["fuel"]
    seller_type = request.form["seller_type"]
    transmission = request.form["transmission"]
    owner = request.form["owner"]

    # Create input dataframe
    input_data = pd.DataFrame({
        "year": [year],
        "km_driven": [km_driven],
        "company": [company],
        "fuel": [fuel],
        "seller_type": [seller_type],
        "transmission": [transmission],
        "owner": [owner]
    })

    # One-hot encode categorical columns
    input_data = pd.get_dummies(
        input_data,
        columns=[
            "company",
            "fuel",
            "seller_type",
            "transmission",
            "owner"
        ]
    )

    # Get the feature names expected by the model
    if hasattr(model, "feature_names_in_"):
        expected_features = model.feature_names_in_

        # Add missing columns
        for column in expected_features:
            if column not in input_data.columns:
                input_data[column] = 0

        # Remove extra columns and arrange in correct order
        input_data = input_data[expected_features]

    # Make prediction
    prediction = model.predict(input_data)[0]

    # Format price
    prediction = round(prediction, 2)

    return render_template(
        "index.html",
        prediction=prediction
    )


if __name__ == "__main__":
    app.run(debug=True)