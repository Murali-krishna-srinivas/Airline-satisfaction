"""Airline Passenger Satisfaction — Streamlit frontend.

Collects passenger, flight and service-rating inputs, sends them to the
FastAPI prediction service, and presents the result with its probability.
The API address comes from a Streamlit secret, then an environment
variable, and finally a local-development default.
"""

import os

import requests
import streamlit as st

st.set_page_config(
    page_title="Airline Passenger Satisfaction",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def get_api_url() -> str:
    """Resolve the prediction API base URL (secret > env > local)."""
    try:
        return st.secrets["API_URL"].rstrip("/")
    except Exception:
        return os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")


API_URL = get_api_url()

RATING_LABELS = {
    "inflight_wifi_service": "Inflight wifi service",
    "departure_arrival_time_convenient": "Departure/arrival time convenient",
    "ease_of_online_booking": "Ease of online booking",
    "gate_location": "Gate location",
    "food_and_drink": "Food and drink",
    "online_boarding": "Online boarding",
    "seat_comfort": "Seat comfort",
    "inflight_entertainment": "Inflight entertainment",
    "on_board_service": "On-board service",
    "leg_room_service": "Leg room service",
    "baggage_handling": "Baggage handling",
    "checkin_service": "Check-in service",
    "inflight_service": "Inflight service",
    "cleanliness": "Cleanliness",
}

RATING_GROUPS = {
    "🛫 Booking & airport": [
        "ease_of_online_booking",
        "departure_arrival_time_convenient",
        "gate_location",
        "online_boarding",
        "checkin_service",
        "baggage_handling",
    ],
    "💺 Onboard comfort": [
        "seat_comfort",
        "leg_room_service",
        "cleanliness",
        "inflight_entertainment",
        "inflight_wifi_service",
    ],
    "🧑‍✈️ Service": [
        "food_and_drink",
        "on_board_service",
        "inflight_service",
    ],
}

DEFAULTS = {
    "gender": "Female",
    "customer_type": "Loyal Customer",
    "age": 30,
    "type_of_travel": "Business travel",
    "travel_class": "Business",
    "flight_distance": 800,
    "departure_delay": 0,
    "arrival_delay": 0,
    **{key: 3 for key in RATING_LABELS},
}

PRESETS = {
    "😊 Happy business traveller": {
        **DEFAULTS,
        **{key: 5 for key in RATING_LABELS},
        "inflight_wifi_service": 4,
        "gate_location": 4,
    },
    "😐 Average economy trip": {
        **DEFAULTS,
        "customer_type": "disloyal Customer",
        "type_of_travel": "Personal Travel",
        "travel_class": "Eco",
        "flight_distance": 1200,
        "departure_delay": 25,
        "arrival_delay": 20,
    },
    "😖 Delayed & disappointed": {
        **DEFAULTS,
        "customer_type": "disloyal Customer",
        "type_of_travel": "Personal Travel",
        "travel_class": "Eco",
        "flight_distance": 2500,
        "departure_delay": 180,
        "arrival_delay": 165,
        **{key: 1 for key in RATING_LABELS},
        "seat_comfort": 2,
        "cleanliness": 2,
    },
}

for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)
st.session_state.setdefault("prediction_result", None)
st.session_state.setdefault("prediction_payload", None)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## ✈️ Satisfaction Predictor")
    st.caption(
        "Gradient Boosting model trained on ~128K passenger records, "
        "served through FastAPI."
    )

    st.markdown("### Try a sample passenger")
    for preset_name, preset_values in PRESETS.items():
        if st.button(preset_name, use_container_width=True):
            st.session_state.update(preset_values)
            st.session_state["prediction_result"] = None
            st.rerun()

    if st.button("↺ Reset to defaults", use_container_width=True):
        st.session_state.update(DEFAULTS)
        st.session_state["prediction_result"] = None
        st.rerun()

    st.divider()
    st.markdown("### Model performance")
    st.metric("Test accuracy", "96.4%")
    st.metric("F1 score", "0.958")
    st.metric("Recall", "94.2%")

    st.divider()
    if st.button("Check API status", use_container_width=True):
        try:
            response = requests.get(f"{API_URL}/", timeout=15)
            if response.status_code == 200:
                st.success("Prediction API is online ✅")
            else:
                st.warning(f"API responded with status {response.status_code}")
        except requests.exceptions.RequestException:
            st.error("Prediction API is not reachable right now.")

    st.divider()
    st.caption(
        "Built by **Velisetti Murali Krishna Srinivas**  \n"
        "[GitHub](https://github.com/Murali-krishna-srinivas) · "
        "[LinkedIn](https://www.linkedin.com/in/velisetti-murali-krishna-srinivas)"
    )

# ----------------------------------------------------------------- header
st.markdown(
    """
    <div style="
        background: linear-gradient(90deg, #0b3d91 0%, #1565c0 55%, #00acc1 100%);
        border-radius: 16px;
        padding: 28px 32px;
        margin-bottom: 18px;
        color: white;
    ">
        <div style="font-size: 2rem; font-weight: 700; line-height: 1.2;">
            ✈️ Airline Passenger Satisfaction
        </div>
        <div style="font-size: 1.05rem; opacity: 0.92; margin-top: 6px;">
            Enter passenger and flight details to predict satisfaction —
            with the model's confidence, not just a label.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

average_rating = sum(st.session_state[key] for key in RATING_LABELS) / len(RATING_LABELS)

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Training records", "~128K")
kpi2.metric("Test accuracy", "96.4%")
kpi3.metric("F1 score", "0.958")
kpi4.metric("Your average service rating", f"{average_rating:.1f} / 5")

predict_tab, about_tab = st.tabs(["🎯 Predict satisfaction", "ℹ️ About the model"])

with predict_tab:
    left, right = st.columns([3, 2], gap="large")

    with left:
        with st.container(border=True):
            st.markdown("### 🧑 Passenger & flight details")
            col1, col2 = st.columns(2)
            with col1:
                st.selectbox("Gender", ["Female", "Male"], key="gender")
                st.selectbox(
                    "Customer type",
                    ["Loyal Customer", "disloyal Customer"],
                    key="customer_type",
                )
                st.number_input("Age", min_value=7, max_value=85, key="age")
                st.number_input(
                    "Flight distance",
                    min_value=31,
                    max_value=5000,
                    key="flight_distance",
                    help="Distance in the same units as the training data.",
                )
            with col2:
                st.selectbox(
                    "Type of travel",
                    ["Business travel", "Personal Travel"],
                    key="type_of_travel",
                )
                st.selectbox(
                    "Class",
                    ["Business", "Eco", "Eco Plus"],
                    key="travel_class",
                )
                st.number_input(
                    "Departure delay (minutes)",
                    min_value=0,
                    max_value=1600,
                    key="departure_delay",
                )
                st.number_input(
                    "Arrival delay (minutes)",
                    min_value=0,
                    max_value=1600,
                    key="arrival_delay",
                )

        with st.container(border=True):
            st.markdown("### ⭐ Service ratings")
            st.caption("0 = not applicable · 1 = very poor · 5 = excellent")
            for group_name, group_keys in RATING_GROUPS.items():
                st.markdown(f"**{group_name}**")
                group_col1, group_col2 = st.columns(2)
                for index, key in enumerate(group_keys):
                    target = group_col1 if index % 2 == 0 else group_col2
                    with target:
                        st.slider(RATING_LABELS[key], 0, 5, key=key)

    with right:
        with st.container(border=True):
            st.markdown("### 📊 Your ratings at a glance")
            # Lightweight HTML bars instead of a chart component, so the
            # summary always renders even if chart assets fail to load.
            bars_html = []
            for key, label in RATING_LABELS.items():
                value = st.session_state[key]
                width = value / 5 * 100
                colour = "#2e7d32" if value >= 4 else "#f9a825" if value >= 3 else "#c62828"
                bars_html.append(
                    f"""
                    <div style="margin-bottom: 8px;">
                        <div style="display: flex; justify-content: space-between;
                                    font-size: 0.85rem;">
                            <span>{label}</span><strong>{value}/5</strong>
                        </div>
                        <div style="background: rgba(128,128,128,0.25);
                                    border-radius: 999px; height: 10px;">
                            <div style="background: {colour}; width: {width:.0f}%;
                                        height: 10px; border-radius: 999px;"></div>
                        </div>
                    </div>
                    """
                )
            st.markdown("".join(bars_html), unsafe_allow_html=True)

            best_key = max(RATING_LABELS, key=lambda k: st.session_state[k])
            worst_key = min(RATING_LABELS, key=lambda k: st.session_state[k])
            st.write(
                f"**Highest rated:** {RATING_LABELS[best_key]} "
                f"({st.session_state[best_key]}/5)"
            )
            st.write(
                f"**Lowest rated:** {RATING_LABELS[worst_key]} "
                f"({st.session_state[worst_key]}/5)"
            )
            st.caption(
                "These describe your inputs only — the model weighs all "
                "features together."
            )

        predict_clicked = st.button(
            "🎯 Predict satisfaction",
            type="primary",
            use_container_width=True,
        )

        if predict_clicked:
            payload = {key: st.session_state[key] for key in DEFAULTS}
            try:
                with st.spinner(
                    "Predicting… the free server may take up to a minute to wake up."
                ):
                    response = requests.post(
                        f"{API_URL}/predict", json=payload, timeout=90
                    )
                if response.status_code == 200:
                    st.session_state["prediction_result"] = response.json()
                    st.session_state["prediction_payload"] = payload
                else:
                    st.session_state["prediction_result"] = None
                    st.error(
                        f"Prediction failed (API status {response.status_code}). "
                        "Please try again."
                    )
            except requests.exceptions.Timeout:
                st.error(
                    "The server is still waking up. Please click Predict again "
                    "in a minute."
                )
            except requests.exceptions.ConnectionError:
                st.error(
                    "Could not reach the FastAPI prediction service. "
                    "Check the API status in the sidebar."
                )

        result = st.session_state.get("prediction_result")
        if result:
            probability = float(result["probability"])
            with st.container(border=True):
                st.markdown("### 🧾 Prediction result")
                if result["prediction"] == 1:
                    st.success(f"😊 **{result['result']}**")
                else:
                    st.error(f"😐 **{result['result']}**")

                st.metric("Satisfaction probability", f"{probability:.1f}%")
                st.progress(min(max(probability / 100, 0.0), 1.0))

                if probability >= 80:
                    st.write("The model is **confident** this passenger is satisfied.")
                elif probability >= 55:
                    st.write("The model leans **satisfied**, but it is not certain.")
                elif probability >= 45:
                    st.write("This is a **borderline** case — close to a coin flip.")
                elif probability >= 20:
                    st.write("The model leans **neutral or dissatisfied**.")
                else:
                    st.write(
                        "The model is **confident** this passenger is neutral "
                        "or dissatisfied."
                    )

                with st.expander("Inputs sent to the model"):
                    st.json(st.session_state.get("prediction_payload") or {})

with about_tab:
    st.markdown("### How this app works")
    st.write(
        "A HistGradientBoosting model was trained on ~128K passenger records. "
        "Logistic Regression, Decision Tree and Random Forest were compared "
        "against it, each tuned with 3-fold cross-validation. The winning "
        "pipeline — scaling and model saved together — is served by a FastAPI "
        "backend that validates every input before predicting."
    )

    st.markdown("### Test-set performance")
    st.markdown(
        """
        | Metric | Score |
        |---|---|
        | Accuracy | 0.964 |
        | Precision | 0.974 |
        | Recall | 0.942 |
        | F1 score | 0.958 |
        """
    )

    st.markdown("### What the model uses")
    st.write(
        "Passenger details (gender, loyalty, age), flight details (travel "
        "type, class, distance), 14 service-quality ratings, departure and "
        "arrival delays, and an engineered average service rating — the same "
        "feature the live average at the top of this page shows."
    )

    st.markdown("### Limitations")
    st.write(
        "The training data is a static survey snapshot with subjective, "
        "self-reported ratings, so predictions reflect patterns in that data "
        "rather than live airline operations. Probabilities are model "
        "estimates, not guarantees."
    )

st.divider()
st.caption(
    "Airline Passenger Satisfaction Prediction · FastAPI + Streamlit + "
    "scikit-learn · Built by Velisetti Murali Krishna Srinivas"
)
