from flask import Flask, request, jsonify
import tensorflow as tf
import numpy as np
import joblib

app = Flask(__name__)

# 1. Load the Assets
# We use the new .keras format you just saved
model = tf.keras.models.load_model('fraud_model.keras')
scaler = joblib.load('scaler.pkl')
threshold = np.load('threshold.npy')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get JSON data from the request
        # Expected format: {"features": [V1, V2, ... V28, Amount]}
        data = request.get_json()
        if not data or 'features' not in data:
            return jsonify({"error": "Invalid input. Please provide 'features' list."}), 400
        
        # Convert to numpy array and reshape for the model (1, 29)
        input_data = np.array(data['features']).reshape(1, -1)
        
        # 2. Preprocess: Scale the 'Amount' 
        # In our data, Amount was the last column (index 28)
        # We MUST use the same scaler from training
        amount_val = input_data[0, 28]
        input_data[0, 28] = scaler.transform([[amount_val]])[0][0]
        
        # 3. Model Inference (Reconstruction)
        reconstruction = model.predict(input_data)
        
        # 4. Calculate Reconstruction Error (MSE)
        mse = np.mean(np.power(input_data - reconstruction, 2))
        
        # 5. Compare against Threshold
        is_fraud = bool(mse > threshold)
        
        return jsonify({
            "is_fraud": is_fraud,
            "reconstruction_error": float(mse),
            "threshold": float(threshold),
            "status": "success"
        })

    except Exception as e:
        return jsonify({"error": str(e), "status": "failed"}), 500

if __name__ == '__main__':
    # Run the Flask app on localhost:5000
    app.run(debug=True, port=5000)