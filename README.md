# Rice Disease Detection System

Full-stack machine learning project for classifying rice leaf diseases from images using a TensorFlow/Keras model.
Includes a FastAPI backend API for inference and a Streamlit frontend UI.

## Project Structure
- `backend/` — FastAPI API + model
- `frontend/` — Streamlit app
- `data/` — datasets (ignored by git by default)

## Run Backend (FastAPI)
```bash
pip install -r backend/requirements.txt
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Open:
- `http://127.0.0.1:8000/`

## Run Frontend (Streamlit)
```bash
pip install -r frontend/requirements.txt
streamlit run frontend/app.py
```

Open:
- `http://127.0.0.1:8501`

## Docker
Build:
```bash
docker build -t rice-disease-app .
```

Run:
```bash
docker run --rm -p 8000:8000 -p 8501:8501 rice-disease-app
```

## Notes
- The `.gitignore` excludes datasets under `data/` and model files like `*.h5` by default.
  If you want the model tracked in git, remove the `*.h5` rule (not recommended for large binaries).

