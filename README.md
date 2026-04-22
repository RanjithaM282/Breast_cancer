# Breast Cancer Detection System

A full-stack web application for breast cancer detection using machine learning.

## Features

- **Modern Medical UI**: Clean, responsive design with white and light blue theme
- **30 Input Fields**: Organized into 3 sections (Mean, Standard Error, Worst features)
- **Real-time Prediction**: Instant cancer type prediction with confidence scores
- **Form Validation**: Ensures all fields are filled before submission
- **Responsive Design**: Works on desktop and mobile devices
- **Loading States**: Visual feedback during processing

## Project Structure

```
Breast_cancer/
├── app.py                          # Flask backend application
├── requirements.txt                 # Python dependencies
├── templates/
│   └── index.html                 # Frontend HTML file
└── Breast_cancer copy/            # Contains ML model files
    ├── model.pkl                  # Trained ML model
    ├── scaler.pkl                 # Feature scaler
    ├── imputer.pkl               # Data imputer
    └── data.csv                  # Training data
```

## Setup Instructions

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Application

```bash
python app.py
```

The application will start on `http://localhost:5000`

### 3. Access the Web Interface

Open your web browser and navigate to `http://localhost:5000`

## API Endpoints

### POST /predict

Accepts 30 tumor feature values and returns cancer prediction.

**Request Body:**
```json
{
    "features": [14.5, 19.5, 92.0, 650.0, 0.08, 0.12, 0.08, 0.05, 0.18, 0.06, 
                0.2, 1.5, 1.5, 20.0, 0.005, 0.02, 0.02, 0.01, 0.02, 0.003,
                16.5, 25.5, 110.0, 850.0, 0.12, 0.25, 0.20, 0.10, 0.25, 0.08]
}
```

**Response:**
```json
{
    "prediction": "Benign",
    "confidence": 92.5
}
```

### GET /health

Health check endpoint to verify the server is running.

**Response:**
```json
{
    "status": "healthy",
    "model_loaded": true
}
```

## Input Features

The system expects 30 numerical features in the following order:

### Mean Features (1-10)
1. mean radius
2. mean texture
3. mean perimeter
4. mean area
5. mean smoothness
6. mean compactness
7. mean concavity
8. mean concave points
9. mean symmetry
10. mean fractal dimension

### Standard Error Features (11-20)
11. radius error
12. texture error
13. perimeter error
14. area error
15. smoothness error
16. compactness error
17. concavity error
18. concave points error
19. symmetry error
20. fractal dimension error

### Worst Features (21-30)
21. worst radius
22. worst texture
23. worst perimeter
24. worst area
25. worst smoothness
26. worst compactness
27. worst concavity
28. worst concave points
29. worst symmetry
30. worst fractal dimension

## Technology Stack

- **Backend**: Flask (Python)
- **Frontend**: HTML5, CSS3, JavaScript
- **Machine Learning**: scikit-learn
- **Styling**: Custom CSS with gradients and animations
- **Icons**: Font Awesome

## Important Notes

- This application is for **educational purposes only**
- Not a substitute for professional medical diagnosis
- Ensure all 30 feature values are provided for accurate predictions
- The model expects numerical input in the correct order

## Troubleshooting

1. **Model Loading Error**: Ensure `model.pkl` and `scaler.pkl` files exist in the `Breast_cancer copy/` directory
2. **Port Conflict**: Change the port in `app.py` if 5000 is already in use
3. **Missing Dependencies**: Run `pip install -r requirements.txt` to install all required packages

## License

This project is for educational and research purposes.
