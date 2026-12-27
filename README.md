# SkyHappy — Airline Passenger Satisfaction Prediction

An end-to-end machine learning project that predicts whether an airline passenger is **satisfied** or **neutral/dissatisfied** from passenger details, flight information, service-quality ratings, and delays — served through a FastAPI backend with a Streamlit frontend.

**Live demo:** https://airline-satisfaction-predict.streamlit.app/

> Note: the free Streamlit deployment sleeps after inactivity. If you see a sleeping page, click **"Yes, get this app back up!"** and give it a minute to wake.

![SkyHappy Streamlit app](docs/skyhappy-app.png)

<p align="center">
  <img src="docs/skyhappy-result.png" alt="SkyHappy prediction result — Satisfied with 99.9% satisfaction probability" width="520">
</p>

## Key results

Trained and evaluated on **~128K passenger records** (separate train/test files).

| Metric | Score |
|---|---|
| Accuracy | 0.964 |
| Precision | 0.974 |
| Recall | 0.942 |
| F1 score | 0.958 |

Final model: **HistGradientBoosting** inside a single scikit-learn pipeline (scaling + model saved together, so training and serving use identical preprocessing).

## How it works

```mermaid
flowchart LR
    A[Passenger + flight inputs<br/>Streamlit UI] -->|POST /predict| B[FastAPI backend]
    B --> C[Input validation<br/>Pydantic ranges + categories]
    C --> D[Feature builder<br/>label codes + Average Service Rating]
    D --> E[Gradient Boosting pipeline<br/>gradient_boosting_pipeline.pkl]
    E --> F[Prediction + satisfaction<br/>probability %]
    F --> A
```

- **Frontend** (`frontend/streamlit_app.py`) collects passenger/flight details and 14 service ratings (0–5), then calls the API and shows the result with a probability bar.
- **Backend** (`backend/fastapi_app.py`) validates every input with Pydantic (age 7–85, flight distance 31–5000, ratings 0–5, delays 0–1600), rebuilds the exact training feature order, and returns the prediction with its probability.
- **Training** (`training/Train.py`) prepares the data, compares four models with hyperparameter tuning, and saves the winning pipeline.

## Approach

1. **Cleaning** — dropped ID columns; median-imputed missing `Arrival Delay in Minutes` using training data only.
2. **Encoding** — label-encoded gender, customer type, type of travel, class, and the satisfaction target.
3. **Feature engineering** — added `Average Service Rating`, the mean of the 14 service-quality ratings, in both training and serving.
4. **Model comparison** — Logistic Regression, Decision Tree, Random Forest, and HistGradientBoosting, each wrapped in a `StandardScaler` pipeline.
5. **Tuning** — `GridSearchCV` with 3-fold cross-validation on the training set only.
6. **Selection & serving** — the tuned Gradient Boosting pipeline was saved as one `.pkl` and loaded by FastAPI, avoiding train/serve preprocessing mismatch.

## Input features

| Group | Features |
|---|---|
| Passenger | Gender, customer type (loyal/disloyal), age |
| Flight | Type of travel, class (Business/Eco/Eco Plus), flight distance |
| Service ratings (0–5) | Inflight wifi, departure/arrival time convenience, ease of online booking, gate location, food and drink, online boarding, seat comfort, inflight entertainment, on-board service, leg room, baggage handling, check-in service, inflight service, cleanliness |
| Delays | Departure delay, arrival delay (minutes) |
| Engineered | Average Service Rating |

## Tech stack

Python · Pandas · NumPy · scikit-learn · FastAPI · Pydantic · Streamlit · joblib

## Repository structure

```
├── backend/
│   ├── fastapi_app.py                  # Prediction API (GET / health, POST /predict)
│   ├── gradient_boosting_pipeline.pkl  # Trained scaler + model pipeline
│   └── requirements.txt
├── frontend/
│   ├── streamlit_app.py                # Streamlit user interface
│   └── requirements.txt
├── training/
│   ├── Train.py                        # Data prep, model comparison, tuning, save
│   └── requirements.txt
└── docs/
    └── MODEL_CARD.md                   # Model details, intended use, limitations
```

## Run locally

**1. Backend**

```bash
cd backend
pip install -r requirements.txt
uvicorn fastapi_app:app --reload --port 8000
```

API docs are then available at `http://127.0.0.1:8000/docs`.

**2. Frontend** (new terminal)

```bash
cd frontend
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The frontend reads the API address from a Streamlit secret `API_URL`, then an `API_URL` environment variable, and defaults to `http://127.0.0.1:8000` for local runs.

## API example

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female",
    "customer_type": "Loyal Customer",
    "age": 30,
    "type_of_travel": "Business travel",
    "travel_class": "Business",
    "flight_distance": 800,
    "inflight_wifi_service": 4,
    "departure_arrival_time_convenient": 4,
    "ease_of_online_booking": 4,
    "gate_location": 4,
    "food_and_drink": 4,
    "online_boarding": 5,
    "seat_comfort": 5,
    "inflight_entertainment": 4,
    "on_board_service": 5,
    "leg_room_service": 4,
    "baggage_handling": 4,
    "checkin_service": 4,
    "inflight_service": 5,
    "cleanliness": 5,
    "departure_delay": 0,
    "arrival_delay": 0
  }'
```

Example response:

```json
{
  "prediction": 1,
  "result": "Satisfied",
  "probability": 96.4
}
```

`probability` is the model's estimated probability (in %) that the passenger is satisfied.

## Retraining

The dataset is not committed to this repository. To retrain:

```bash
cd training
pip install -r requirements.txt
# place train.csv and test.csv in this folder
python Train.py
```

This compares and tunes the four models, prints test metrics for each one, and saves `gradient_boosting_pipeline.pkl` into `backend/`, ready to serve. Keep the backend `scikit-learn` version aligned with the version used for training, since pickle files are version-sensitive.

## Limitations and next improvements

- The dataset is a static survey snapshot, so predictions reflect patterns in that data, not live airline operations.
- No EDA notebook or feature-importance analysis is committed yet — adding both is the next documentation step.
- Automated API tests and a model-metrics report generated by the training script are planned.
- The free-tier deployment sleeps when idle, so the first prediction after a quiet period can take up to a minute.

## Author

**Velisetti Murali Krishna Srinivas** — B.Tech ECE (2026), AI/ML Engineer

[GitHub](https://github.com/Murali-krishna-srinivas) · [LinkedIn](https://www.linkedin.com/in/velisetti-murali-krishna-srinivas)
