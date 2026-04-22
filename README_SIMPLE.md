# Simple Breast Cancer Detection System

A much simpler version that uses only Python's built-in HTTP server - no Flask required!

## 🚀 Quick Start

### 1. Install only the ML dependencies
```bash
pip install numpy joblib scikit-learn
```

### 2. Run the simple server
```bash
python simple_server.py
```

### 3. Open your browser
Go to: http://localhost:8000

## 📁 Files

- `simple_server.py` - Simple Python HTTP server (no Flask needed)
- `simple_index.html` - Clean HTML frontend with embedded CSS/JS
- `Breast_cancer copy/` - Contains your trained model files

## ✨ Features

**Simple Frontend:**
- Clean medical UI with blue/white theme
- 30 input fields in 3 organized sections
- Real-time validation
- Color-coded results (green=Benign, red=Malignant)
- No external dependencies - pure HTML/CSS/JS

**Simple Backend:**
- Uses Python's built-in `http.server` (no Flask)
- Loads your existing `model.pkl` and `scaler.pkl`
- RESTful API: POST `/predict`
- CORS support for frontend communication

## 🔧 API Endpoints

- `GET /` - Serves the HTML frontend
- `POST /predict` - Makes cancer prediction
- `GET /health` - Health check endpoint

## 📊 Prediction Request

```json
POST /predict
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

## 🎯 Why This Version is Easier

1. **No Flask** - Uses Python's built-in HTTP server
2. **Fewer Dependencies** - Only needs ML libraries
3. **Single File Backend** - Everything in `simple_server.py`
4. **Embedded Frontend** - All CSS/JS in the HTML file
5. **No Templates** - Direct HTML serving
6. **No Virtual Environment Required** (but recommended)

## 🛠️ Troubleshooting

**Model Loading Error:**
- Ensure `model.pkl` and `scaler.pkl` exist in `Breast_cancer copy/`
- Check that the files were saved with `joblib` (not `pickle`)

**Port Already in Use:**
- Change port in `simple_server.py` line 85: `server_address = ('', 8080)`

**Permission Issues:**
- Run as administrator if needed
- Or use user installation: `pip install --user numpy joblib scikit-learn`

## 📱 Mobile Friendly

The responsive design works on:
- Desktop computers
- Tablets
- Mobile phones

## ⚠️ Medical Disclaimer

This application is for **educational purposes only** and should not be used as a substitute for professional medical diagnosis.
