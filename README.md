Credit Card Fraud Detection using Autoencoders
This project implements an unsupervised deep learning model to detect fraudulent credit card transactions. Instead of using a traditional classifier, I built an Autoencoder using Keras to identify anomalies based on reconstruction error.

Project Overview
Fraudulent transactions are rare (less than 0.2% of the dataset). Standard classification models often struggle with such extreme imbalance. This project uses an Anomaly Detection approach:The model is trained only on normal transactions to learn their patterns.When a fraudulent transaction occurs, the model fails to reconstruct it accurately.Transactions with a high Reconstruction Error are flagged as potential fraud.

Dataset
DatasetSource: Credit Card Fraud Detection 
DatasetFeatures: 28 PCA-transformed variables ($V1-V28$), transaction Amount, and Time.
Imbalance: 492 frauds out of 284,807 transactions (0.17%).

Model Architecture
I built a Bottleneck Autoencoder using the Keras Functional API:
Encoder: Compresses 29 input features down to a 7-dimension latent space using Tanh and ReLU activations.
Decoder: Reconstructs the 7-dimension representation back to the original 29 features.
Loss Function: Mean Squared Error (MSE).
Optimizer: Adam.📈 Key 

ResultsTraining 
Health: The training and validation loss converged smoothly, showing no signs of overfitting.
Separation: Fraudulent transactions exhibited a significantly higher average reconstruction error compared to normal ones.
Detection Threshold: The threshold was set at the 95th percentile of normal reconstruction errors to balance fraud detection (Recall) and false alarms (Precision).

Deployment (Flask API)
The project includes a production-ready Flask API that allows real-time fraud scoring.Input: JSON object containing 29 transaction features.Output: A boolean is_fraud prediction based on the learned threshold.
Project Structure
├── credit_card_fraud_detection.ipynb  # Data analysis & Model training
├── app.py                            # Flask API for real-time inference
├── fraud_model.keras                 # Saved Keras model
├── scaler.pkl                        # Preprocessing scaler
└── threshold.npy                     # Optimized detection threshold

Tech Stack
Language: Python
Deep Learning: 
TensorFlow / Keras
Data Science: Pandas, NumPy, Scikit-learn
Visualization: Matplotlib, Seaborn
API: Flask
