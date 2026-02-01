# RoboData Engine — End-to-End ML Data Engine for Robot Fleet Logs

RoboData Engine is a machine learning data engine designed to simulate, label, train, and evaluate models on robot fleet log data.  
It demonstrates how robotics and AI teams build internal tooling for data ingestion, human labeling, ML training, evaluation, and deployment.

This project demonstrates

- Large Python codebase organization
- Data pipelines and validation
- Human-in-the-loop labeling systems
- Model training and evaluation
- ML experimentation and benchmarking
- API-based access to results
- Automated testing and reproducibility


##  Key Features

- **Synthetic robot fleet log generation**
- **Data validation and cleaning**
- **Human-in-the-loop labeling UI (Streamlit)**
- **Model training**
  - Logistic Regression (baseline)
  - PyTorch Tiny MLP (deep learning)
- **Evaluation metrics**
  - Accuracy, Precision, Recall, F1
  - Confusion matrix
- **Model leaderboard**
- **REST API (FastAPI)**
- **Automated tests (pytest)**
- **Reproducible pipeline using Makefile**

---

## 🔄 Pipeline Overview

Ingest Logs
↓
Validate & Clean
↓
Label Data (Streamlit UI)
↓
Train Models
↓
Evaluate & Rank
↓
Serve Results via API

---

## Screenshots

### Labeling UI
![Labeling UI](docs/screenshots/labeling_ui.png)

### Training & Evaluation
![Training Output](docs/screenshots/logs.png)

### API Leaderboard
![API Leaderboard](docs/screenshots/api_leaderboard.png)

---

## Tech Stack

- **Language:** Python
- **ML:** scikit-learn, PyTorch
- **UI:** Streamlit
- **API:** FastAPI
- **Data:** pandas, numpy
- **Testing:** pytest
- **Infrastructure:** Makefile, virtualenv

---

## 🛠️ Setup & Run (Mac)

### 1️⃣ Create virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

### 2️⃣ Run the pipeline
make ingest
make clean
make label

➡️ Label at least 30 rows (normal / anomaly) in the UI.
Then run:
make train
make eval
make test
make api

Local URL: http://localhost:8501
http://127.0.0.1:8000/health
http://127.0.0.1:8000/leaderboard
http://127.0.0.1:8000/logs?limit=5