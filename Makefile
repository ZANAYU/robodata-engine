PY=python

ingest:
	$(PY) -m robodata_engine.ingest.ingest --out data/raw/logs.csv --n 2500 --seed 7

clean:
	$(PY) -m robodata_engine.core.validate --in data/raw/logs.csv --out data/processed/logs_clean.csv --report reports/validation_report.json

label:
	streamlit run src/robodata_engine/ui/app.py

train:
	$(PY) -m robodata_engine.ml.train_sklearn --data data/processed/logs_clean.csv --labels data/labels/labels.csv --out models/sklearn_model.pkl
	$(PY) -m robodata_engine.ml.train_torch --data data/processed/logs_clean.csv --labels data/labels/labels.csv --out models/torch_model.pt

eval:
	$(PY) -m robodata_engine.ml.evaluate --data data/processed/logs_clean.csv --labels data/labels/labels.csv --sk models/sklearn_model.pkl --out reports


test:
	pytest -q

api:
	uvicorn robodata_engine.api.main:app --reload --port 8000
