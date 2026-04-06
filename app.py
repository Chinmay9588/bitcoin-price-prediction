# Import necessary libraries
from flask import Flask, render_template, request
import joblib
import pandas as pd

# Create Flask app
app = Flask(__name__)

# Load trained Prophet model
model = joblib.load('bitcoin_prophet_model1.pkl')

# Home route
@app.route('/')
def home():
    return render_template('index.html')

# Prediction route
@app.route('/predict', methods=['POST'])
def predict_prophet():
    try:
        # Get input from form
        start_date = request.form['start']
        end_date = request.form['end']

        # Convert to datetime
        start = pd.to_datetime(start_date)
        end = pd.to_datetime(end_date)

        # Create future dataframe
        future_df = pd.DataFrame({'ds': pd.date_range(start=start, end=end)})

        # Make prediction using Prophet model
        forecast = model.predict(future_df)

        # Extract required columns
        prediction_df = forecast[['ds', 'yhat']]

        # Convert to HTML table
        prediction_html = prediction_df.to_html(index=False)

        return render_template('index.html', prediction=prediction_html)

    except Exception as e:
        return render_template('index.html', prediction=f"Error: {e}")

# Run Flask app
if __name__ == "__main__":
    app.run(debug=True)