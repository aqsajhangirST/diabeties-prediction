---
title: Diabetes Prediction API
emoji: 🩺
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Diabetes Prediction API

FastAPI backend serving a tuned diabetes-risk classifier trained on the Pima Indians Diabetes dataset.

- `GET /api/results` — model comparison metrics and ROC curve data
- `POST /api/predict` — run a prediction on patient measurements

Frontend dashboard: https://aqsajhangirst.github.io/diabeties-prediction/
Live API: https://azinabje-diabietiespredication.hf.space
