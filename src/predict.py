import joblib
import numpy as np

# Load saved model and scaler
model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')

# Example sample: a premium wine's chemical properties
# Features: alcohol, malic_acid, ash, alcalinity_of_ash, magnesium,
#           total_phenols, flavanoids, nonflavanoid_phenols, proanthocyanins,
#           color_intensity, hue, od280/od315_of_diluted_wines, proline
sample_data = np.array([[14.23, 1.71, 2.43, 15.6, 127.0,
                          2.80, 3.06, 0.28, 2.29,
                          5.64, 1.04, 3.92, 1065.0]])

# Scale input
sample_scaled = scaler.transform(sample_data)

# Prediction
prediction = model.predict(sample_scaled)

if prediction[0] == 1:
    print("Premium Wine Quality Detected")
else:
    print("Standard Wine Quality")
