# Model Card — SkyHappy (Airline Passenger Satisfaction)

## Model details

- **Task:** Binary classification — `Satisfied` vs `Neutral or Dissatisfied`
- **Model:** HistGradientBoosting classifier inside a scikit-learn `Pipeline` (`StandardScaler` + model), saved as `backend/gradient_boosting_pipeline.pkl`
- **Serving:** FastAPI `POST /predict`, with Pydantic input validation; Streamlit frontend
- **Training code:** `training/Train.py`

## Intended use

Estimating passenger satisfaction from survey-style service ratings and flight details, for learning and portfolio demonstration. It is not intended for operational airline decisions about individual passengers.

## Training data

- ~128K passenger records across separate train/test files (dataset not committed to this repository)
- Features: passenger demographics and loyalty, travel type and class, flight distance, 14 service-quality ratings (0–5), departure/arrival delays, plus the engineered `Average Service Rating`
- Preprocessing: ID columns dropped, median imputation for missing arrival delay (fit on training data only), label encoding for categorical fields

## Model selection

Logistic Regression, Decision Tree, Random Forest, and HistGradientBoosting were compared as scaler pipelines and tuned with `GridSearchCV` (3-fold cross-validation, training data only). The tuned Gradient Boosting pipeline was selected for serving.

## Performance (test set)

| Metric | Score |
|---|---|
| Accuracy | 0.964 |
| Precision | 0.974 |
| Recall | 0.942 |
| F1 score | 0.958 |

The API also returns the predicted satisfaction probability, so borderline cases are visible instead of only a hard label.

## Limitations

- Survey data is a static snapshot; service expectations and operations change over time.
- Ratings are subjective and self-reported, and the model can inherit biases present in the survey (for example, demographic fields such as gender are among the inputs).
- Probabilities are model estimates, not calibrated guarantees.
- Pickle artifacts are sensitive to the scikit-learn version; retrain and redeploy together when upgrading.
