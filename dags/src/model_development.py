import os
import pickle
import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# Load data from a CSV file
def load_data():
    data_path = Path(__file__).resolve().parents[1] / "data" / "advertising.csv"
    return str(data_path)

# Preprocess the data
def data_preprocessing(data_path):
    data = pd.read_csv(data_path)
    X = data.drop(['Timestamp', 'Clicked on Ad', 'Ad Topic Line', 'Country', 'City'], axis=1)
    y = data['Clicked on Ad']

    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    num_columns = ['Daily Time Spent on Site', 'Age', 'Area Income', 'Daily Internet Usage', 'Male']

    # Define a column transformer for preprocessing
    ct = make_column_transformer(
        (MinMaxScaler(), num_columns),
        (StandardScaler(), num_columns),
        remainder='passthrough'
    )

    # Transform the training and testing data
    X_train = ct.fit_transform(X_train)
    X_test = ct.transform(X_test)

    processed_path = Path(__file__).resolve().parents[1] / "data" / "preprocessed.pkl"
    with open(processed_path, "wb") as f:
        pickle.dump((X_train, X_test, y_train.values, y_test.values), f)

    return str(processed_path)

# Build and save a logistic regression model
def build_model(data, filename):
    if isinstance(data, str):
        with open(data, "rb") as f:
            data = pickle.load(f)

    X_train, X_test, y_train, y_test = data

    model_dir = Path(__file__).resolve().parents[1] / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    output_path = model_dir / filename
    hash_path = model_dir / "data_hash.txt"
    metadata_path = model_dir / "model_metadata.json"

    data_file = Path(__file__).resolve().parents[1] / "data" / "advertising.csv"
    data_hash = hashlib.sha256(data_file.read_bytes()).hexdigest()

    if output_path.exists() and hash_path.exists() and hash_path.read_text().strip() == data_hash:
        previous_accuracy = None
        if metadata_path.exists():
            try:
                previous_accuracy = json.loads(metadata_path.read_text()).get("test_accuracy")
            except Exception:
                previous_accuracy = None
        return {
            "model_path": str(output_path),
            "test_accuracy": previous_accuracy,
            "data_hash": data_hash,
            "skipped_retrain": True
        }

    # Create and train a logistic regression model with the best parameters
    lr_clf = LogisticRegression()
    lr_clf.fit(X_train, y_train)

    # Save the trained model to a file
    pickle.dump(lr_clf, open(output_path, 'wb'))
    model_score = lr_clf.score(X_test, y_test)

    hash_path.write_text(data_hash)
    metadata_path.write_text(
        json.dumps(
            {
                "model_path": str(output_path),
                "test_accuracy": float(model_score),
                "data_hash": data_hash,
                "skipped_retrain": False
            }
        )
    )

    return {
        "model_path": str(output_path),
        "test_accuracy": float(model_score),
        "data_hash": data_hash,
        "skipped_retrain": False
    }


def evaluate_model(model_result, min_accuracy=0.90):
    accuracy = model_result.get("test_accuracy")
    skipped = bool(model_result.get("skipped_retrain", False))

    if skipped and accuracy is None:
        return {
            "passed": True,
            "reason": "Retraining skipped because input data hash did not change"
        }

    if accuracy is None:
        raise ValueError("Model accuracy is unavailable")

    if float(accuracy) < float(min_accuracy):
        raise ValueError(f"Model accuracy {accuracy:.4f} is below threshold {float(min_accuracy):.4f}")

    return {
        "passed": True,
        "threshold": float(min_accuracy),
        "accuracy": float(accuracy),
        "reason": "Model quality threshold passed"
    }


# Load a saved logistic regression model and evaluate it
def load_model(data, filename):
    X_train, X_test, y_train, y_test = data
    output_path = os.path.join(os.path.dirname(__file__), "../model", filename)
    # Load the saved model from a file
    loaded_model = pickle.load(open(output_path, 'rb'))

    # Make predictions on the test data and print the model's score
    predictions = loaded_model.predict(X_test)
    print(f"Model score on test data: {loaded_model.score(X_test, y_test)}")

    return predictions[0]


if __name__ == '__main__':
    x = load_data()
    x = data_preprocessing(x)
    build_model(x, 'model.sav')
