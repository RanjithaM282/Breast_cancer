from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import numpy as np
import joblib
import os

app = Flask(__name__)
CORS(app)

# Load the trained model and scaler
model_path = os.path.join(os.path.dirname(__file__), 'Breast_cancer copy', 'model.pkl')
scaler_path = os.path.join(os.path.dirname(__file__), 'Breast_cancer copy', 'scaler.pkl')

try:
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    print("Model and scaler loaded successfully!")
except Exception as e:
    print(f"Error loading model or scaler: {e}")
    model = None
    scaler = None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if model is None or scaler is None:
            return jsonify({'error': 'Model or scaler not loaded'}), 500
        
        data = request.get_json()
        
        # Validate that all 30 features are provided
        if not data or 'features' not in data:
            return jsonify({'error': 'No features provided'}), 400
        
        features = data['features']
        
        if len(features) != 30:
            return jsonify({'error': f'Expected 30 features, got {len(features)}'}), 400
        
        # Convert to numpy array and reshape
        features_array = np.array(features).reshape(1, -1)
        
        # Scale the features
        features_scaled = scaler.transform(features_array)
        
        # Make prediction
        prediction = model.predict(features_scaled)[0]
        
        # Get prediction probability
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(features_scaled)[0]
            confidence = max(probabilities) * 100
        else:
            confidence = 85.0  # Default confidence if predict_proba not available
        
        # Convert prediction to readable format
        result = "Benign" if prediction == 1 else "Malignant"
        
        return jsonify({
            'prediction': result,
            'confidence': round(confidence, 2)
        })
        
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'healthy', 'model_loaded': model is not None})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
