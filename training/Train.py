"""Train the airline passenger satisfaction model.

Reads train.csv and test.csv (place them in this folder, or in the
folder you run the script from), compares four classifiers with
hyperparameter tuning, prints test metrics for each tuned model, and
saves the Gradient Boosting pipeline for the FastAPI backend.

Preprocessing, features, models and tuning grids are unchanged from the
original training run, so retraining reproduces the same model setup.
"""

import pickle
import warnings
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")  # hide warning messages

SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_FILENAME = "gradient_boosting_pipeline.pkl"

RATING_COLUMNS = [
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
]

# Explicit codes, identical to the LabelEncoder codes from the original
# run. Writing them out keeps training and serving in agreement and
# makes unknown categories fail loudly instead of silently shifting.
CATEGORY_CODES = {
    "Gender": {"Female": 0, "Male": 1},
    "Customer Type": {"Loyal Customer": 0, "disloyal Customer": 1},
    "Type of Travel": {"Business travel": 0, "Personal Travel": 1},
    "Class": {"Business": 0, "Eco": 1, "Eco Plus": 2},
    "satisfaction": {"neutral or dissatisfied": 0, "satisfied": 1},
}


def find_data_file(filename: str) -> Path:
    """Find a dataset file beside this script or in the working folder."""
    for folder in (SCRIPT_DIR, Path.cwd()):
        candidate = folder / filename
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"{filename} not found. Place it in {SCRIPT_DIR} and run again."
    )


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the train/test files and drop ID columns."""
    train = pd.read_csv(find_data_file("train.csv"))
    test = pd.read_csv(find_data_file("test.csv"))
    train = train.drop(columns=["Unnamed: 0", "id"], errors="ignore")
    test = test.drop(columns=["Unnamed: 0", "id"], errors="ignore")
    return train, test


def preprocess(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Impute, encode and engineer features the same way for both sets."""
    # Median imputation, fit on training data only to avoid leakage.
    delay_column = ["Arrival Delay in Minutes"]
    imputer = SimpleImputer(strategy="median")
    train[delay_column] = imputer.fit_transform(train[delay_column])
    test[delay_column] = imputer.transform(test[delay_column])

    # Categorical encoding with the fixed codes above.
    for column, codes in CATEGORY_CODES.items():
        for frame in (train, test):
            encoded = frame[column].map(codes)
            if encoded.isna().any():
                unknown = sorted(frame.loc[encoded.isna(), column].unique())
                raise ValueError(f"Unknown values in {column!r}: {unknown}")
            frame[column] = encoded

    # Engineered feature: mean of the 14 service ratings.
    train["Average Service Rating"] = train[RATING_COLUMNS].mean(axis=1)
    test["Average Service Rating"] = test[RATING_COLUMNS].mean(axis=1)
    return train, test


def build_models() -> dict:
    """The four candidate models, each in a scaling pipeline."""
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Gradient Boosting": HistGradientBoostingClassifier(random_state=42),
    }
    return {
        name: Pipeline([("scaler", StandardScaler()), ("model", model)])
        for name, model in models.items()
    }


# Hyperparameter grids ("model__" means a setting of the pipeline's
# model step). Unchanged from the original run.
PARAM_GRIDS = {
    "Logistic Regression": {"model__C": [0.1, 1, 10]},
    "Decision Tree": {"model__max_depth": [10, 20, None], "model__min_samples_leaf": [1, 5]},
    "Random Forest": {"model__n_estimators": [100, 200], "model__max_depth": [None, 20]},
    "Gradient Boosting": {"model__learning_rate": [0.05, 0.1, 0.2], "model__max_iter": [200, 400]},
}


def tune_models(pipelines: dict, X_train: pd.DataFrame, y_train: pd.Series) -> dict:
    """Fit each pipeline, then tune it with 3-fold cross-validation."""
    tuned_models = {}
    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        search = GridSearchCV(pipe, PARAM_GRIDS[name], cv=3, scoring="accuracy")
        search.fit(X_train, y_train)  # tune using the training data only
        tuned_models[name] = search.best_estimator_
        print(f"{name}: best params {search.best_params_}")
    return tuned_models


def evaluate_models(tuned_models: dict, X_test: pd.DataFrame, y_test: pd.Series) -> None:
    """Print test metrics for every tuned model."""
    print("\nTest-set results:")
    for name, model in tuned_models.items():
        predictions = model.predict(X_test)
        print(
            f"  {name:<22} accuracy={accuracy_score(y_test, predictions):.3f}  "
            f"precision={precision_score(y_test, predictions, zero_division=0):.3f}  "
            f"recall={recall_score(y_test, predictions, zero_division=0):.3f}  "
            f"f1={f1_score(y_test, predictions, zero_division=0):.3f}"
        )


def save_model(model) -> Path:
    """Save the pipeline where the backend expects it."""
    backend_dir = SCRIPT_DIR.parent / "backend"
    output_path = (backend_dir if backend_dir.exists() else Path.cwd()) / MODEL_FILENAME
    with open(output_path, "wb") as file:
        pickle.dump(model, file)
    return output_path


def main() -> None:
    train, test = preprocess(*load_data())

    X_train = train.drop(columns="satisfaction")
    y_train = train["satisfaction"]
    X_test = test.drop(columns="satisfaction")
    y_test = test["satisfaction"]

    tuned_models = tune_models(build_models(), X_train, y_train)
    evaluate_models(tuned_models, X_test, y_test)

    print("\nscikit-learn version used for saving:", sklearn.__version__)
    output_path = save_model(tuned_models["Gradient Boosting"])
    print(f"Successfully saved the unified pipeline as: {output_path}")


if __name__ == "__main__":
    main()
