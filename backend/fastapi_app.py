"""Airline passenger satisfaction prediction API.

Loads the trained Gradient Boosting pipeline and exposes:
- GET/HEAD /        health check
- POST     /predict satisfaction prediction with probability

The feature names, order, category codes and validation ranges in this
file intentionally match training/Train.py exactly, so the served model
receives inputs in the same form it was trained on.
"""

from pathlib import Path
from typing import Annotated, Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "gradient_boosting_pipeline.pkl"

app = FastAPI(
    title="SkyHappy — Airline Passenger Satisfaction API",
    description="Predicts passenger satisfaction from flight and service ratings.",
    version="1.0.0",
)

# Loaded once at startup; a missing or incompatible model file fails fast
# here instead of failing on the first prediction request.
model = joblib.load(MODEL_PATH)

Rating = Annotated[int, Field(ge=0, le=5)]  # a rating from 0 to 5


class PassengerInput(BaseModel):
    """One passenger's details, validated before prediction."""

    gender: Literal["Female", "Male"]
    customer_type: Literal["Loyal Customer", "disloyal Customer"]
    age: int = Field(ge=7, le=85)
    type_of_travel: Literal["Business travel", "Personal Travel"]
    travel_class: Literal["Business", "Eco", "Eco Plus"]
    flight_distance: int = Field(ge=31, le=5000)
    inflight_wifi_service: Rating
    departure_arrival_time_convenient: Rating
    ease_of_online_booking: Rating
    gate_location: Rating
    food_and_drink: Rating
    online_boarding: Rating
    seat_comfort: Rating
    inflight_entertainment: Rating
    on_board_service: Rating
    leg_room_service: Rating
    baggage_handling: Rating
    checkin_service: Rating
    inflight_service: Rating
    cleanliness: Rating
    departure_delay: int = Field(ge=0, le=1600)
    arrival_delay: int = Field(ge=0, le=1600)


# Same codes that LabelEncoder gave during training.
GENDER_CODES = {"Female": 0, "Male": 1}
CUSTOMER_CODES = {"Loyal Customer": 0, "disloyal Customer": 1}
TRAVEL_CODES = {"Business travel": 0, "Personal Travel": 1}
CLASS_CODES = {"Business": 0, "Eco": 1, "Eco Plus": 2}

# Rating fields in the order used during training.
RATING_FIELDS = (
    "inflight_wifi_service",
    "departure_arrival_time_convenient",
    "ease_of_online_booking",
    "gate_location",
    "food_and_drink",
    "online_boarding",
    "seat_comfort",
    "inflight_entertainment",
    "on_board_service",
    "leg_room_service",
    "baggage_handling",
    "checkin_service",
    "inflight_service",
    "cleanliness",
)

# Column names and order exactly as in X_train.
FEATURE_COLUMNS = [
    "Gender",
    "Customer Type",
    "Age",
    "Type of Travel",
    "Class",
    "Flight Distance",
    "Inflight wifi service",
    "Departure/Arrival time convenient",
    "Ease of Online booking",
    "Gate location",
    "Food and drink",
    "Online boarding",
    "Seat comfort",
    "Inflight entertainment",
    "On-board service",
    "Leg room service",
    "Baggage handling",
    "Checkin service",
    "Inflight service",
    "Cleanliness",
    "Departure Delay in Minutes",
    "Arrival Delay in Minutes",
    "Average Service Rating",
]


def build_feature_frame(data: PassengerInput) -> pd.DataFrame:
    """Turn validated input into the one-row frame the model expects."""
    ratings = [getattr(data, field) for field in RATING_FIELDS]

    # Extra feature created during training.
    average_rating = sum(ratings) / len(ratings)

    row = [
        GENDER_CODES[data.gender],
        CUSTOMER_CODES[data.customer_type],
        data.age,
        TRAVEL_CODES[data.type_of_travel],
        CLASS_CODES[data.travel_class],
        data.flight_distance,
        *ratings,
        data.departure_delay,
        data.arrival_delay,
        average_rating,
    ]
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


@app.api_route("/", methods=["GET", "HEAD"])
def home() -> dict:
    """Health check (Render and uptime pingers can call this)."""
    return {"status": "ok"}


@app.post("/predict")
def predict(data: PassengerInput) -> dict:
    """Predict satisfaction and return the label with its probability."""
    features = build_feature_frame(data)

    prediction = int(model.predict(features)[0])
    probability = float(model.predict_proba(features)[0][1] * 100)
    result = "Satisfied" if prediction == 1 else "Neutral or Dissatisfied"

    return {
        "prediction": prediction,
        "result": result,
        "probability": round(probability, 1),
    }
