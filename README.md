# ❤️ Heart Health Monitoring System

An end-to-end **AI-powered heart disease risk prediction system** with a Streamlit frontend, FastAPI backend, and full DevOps pipeline (Docker + CI/CD).

---

## 📁 Project Structure

```
unit_5_hwsw/
├── backend/
│   ├── app.py                  # FastAPI application
│   └── requirements.txt        # Backend dependencies
├── frontend/
│   ├── app.py                  # Streamlit UI
│   └── requirements.txt        # Frontend dependencies
├── model/
│   ├── train_model.py          # Model training script
│   └── model.pkl               # Trained model (generated)
├── .github/
│   └── workflows/
│       └── ci.yml              # GitHub Actions CI/CD
├── Dockerfile.backend          # Docker image for FastAPI
├── Dockerfile.frontend         # Docker image for Streamlit
├── docker-compose.yml          # Compose file for both services
├── requirements.txt            # Root dependencies (all-in-one)
├── .gitignore
├── .dockerignore
└── README.md
```

---

## 🚀 Quick Start (Local — No Docker)

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the model

```bash
python model/train_model.py
```

This generates `model/model.pkl`.

### 3. Start the backend

```bash
uvicorn backend.app:app --reload --port 8000
```

The API is now live at **http://localhost:8000**

- Health check: `GET http://localhost:8000/health`
- Predict: `POST http://localhost:8000/predict`
- Docs: `http://localhost:8000/docs`

### 4. Start the frontend (new terminal)

```bash
streamlit run frontend/app.py
```

Streamlit opens at **http://localhost:8501**

---

## 🐳 Docker Deployment

### Build & run with Docker Compose

```bash
# Make sure model.pkl exists first
python model/train_model.py

# Build and start both services
docker-compose up --build
```

| Service  | URL                     |
|----------|-------------------------|
| Frontend | http://localhost:8501    |
| Backend  | http://localhost:8000    |
| API Docs | http://localhost:8000/docs |

### Stop

```bash
docker-compose down
```

---

## 🔗 API Reference

### `GET /health`

```json
{ "status": "healthy", "service": "heart-health-api" }
```

### `POST /predict`

**Request body:**

```json
{
  "age": 55,
  "sex": 1,
  "cp": 2,
  "trestbps": 140,
  "chol": 250,
  "fbs": 0,
  "restecg": 1,
  "thalach": 150,
  "exang": 0,
  "oldpeak": 2.3
}
```

**Response:**

```json
{
  "prediction": 1,
  "probability": 0.7842
}
```

| Field       | Description                            |
|-------------|----------------------------------------|
| prediction  | `0` = Healthy, `1` = At Risk           |
| probability | Probability of heart disease (0.0–1.0) |

---

## ⚙️ CI/CD (GitHub Actions)

The pipeline (`.github/workflows/ci.yml`) runs on every push/PR to `main`:

1. **Install dependencies** — `pip install -r requirements.txt`
2. **Train model** — generates `model.pkl`
3. **Start backend** — runs FastAPI server
4. **Health check** — `curl /health`
5. **Prediction test** — `curl POST /predict` with sample data
6. **Build Docker images** — builds both backend & frontend images

---

## ☁️ Optional Cloud Deployment

### Render
1. Create a new **Web Service** → connect your GitHub repo
2. Build command: `pip install -r backend/requirements.txt && python model/train_model.py`
3. Start command: `uvicorn backend.app:app --host 0.0.0.0 --port 8000`

### HuggingFace Spaces (Frontend)
1. Create a new **Space** (Streamlit SDK)
2. Upload `frontend/app.py` and `frontend/requirements.txt`
3. Set env var: `BACKEND_URL=https://your-render-backend.onrender.com`

### Railway
1. Connect repo → Railway auto-detects Docker
2. Deploy using `docker-compose.yml`

---

## 🛠 Tech Stack

| Component | Technology |
|-----------|-----------|
| Frontend  | Streamlit 1.38 |
| Backend   | FastAPI 0.115 + Uvicorn |
| ML Model  | scikit-learn (Logistic Regression) |
| Container | Docker + Docker Compose |
| CI/CD     | GitHub Actions |

---

## 📜 License

This project is for educational purposes (BTech college project demo).
