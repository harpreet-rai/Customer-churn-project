from flask import Flask, render_template, request, url_for
import joblib
import numpy as np

app = Flask(__name__)

# Model aur Scaler load kar
model = joblib.load('churn_model.pkl')
scaler = joblib.load('scaler.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Input fetch karna
    tenure = float(request.form['tenure'])
    monthly = float(request.form['monthly_charges'])
    total = float(request.form['total_charges'])
    
    # Dummy array for features (match training size)
    features = np.zeros(19)
    features[4] = tenure
    features[17] = monthly
    features[18] = total
    
    scaled = scaler.transform([features])
    prediction = model.predict(scaled)
    
    output = "🚨 Customer might Churn!" if prediction[0] == 1 else "✅ Customer is Loyal."
    return render_template('index.html', prediction_text=output)

if __name__ == "__main__":
    app.run(debug=True)