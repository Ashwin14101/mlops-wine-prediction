# Wine Quality Prediction using SVM with CI/CD Automation

## Overview
This project demonstrates a complete MLOps pipeline for Wine Quality Prediction using a Support Vector Machine (SVM) with a Polynomial Kernel.

## Technologies Used
- **Machine Learning**: Scikit-learn (SVM - Polynomial Kernel)
- **Web Interface**: Streamlit
- **Containerization**: Docker
- **CI/CD**: GitHub Actions
- **Language**: Python 3.10

## Project Structure
```
mlops-wine-prediction/
│
├── data/
│
├── src/
│   ├── train.py          # Model training script
│   └── predict.py        # Prediction testing script
│
├── app.py                # Streamlit web application
├── requirements.txt      # Python dependencies
├── Dockerfile            # Docker containerization
├── model.pkl             # Trained SVM model
├── scaler.pkl            # Feature scaler
│
├── .github/
│   └── workflows/
│       └── ci.yml        # GitHub Actions CI/CD pipeline
│
└── README.md
```

## Model
- **Algorithm**: Support Vector Machine (SVM)
- **Kernel**: Polynomial (degree=3)
- **Task**: Binary Classification (Premium Wine vs Standard Wine)
- **Dataset**: UCI Wine Dataset (via scikit-learn)

## Running Locally

### Train the Model
```bash
python src/train.py
```

### Run the Streamlit App
```bash
streamlit run app.py
```

### Build Docker Image
```bash
docker build -t wine-quality-app .
```

### Run Docker Container
```bash
docker run -p 8501:8501 wine-quality-app
```

## CI/CD Pipeline
The GitHub Actions pipeline automatically:
1. Installs dependencies
2. Trains the model
3. Tests predictions
4. Builds Docker image

**Author**: Kotha Ashwin | **PRN**: 230200022
