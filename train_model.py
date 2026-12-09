import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# --------------------------------
# Load dataset
# --------------------------------

DATA_FILE = "gesture_data.csv"

df = pd.read_csv(DATA_FILE)


# --------------------------------
# Separate features and labels
# --------------------------------

# Our ML input consists ONLY of the 63 landmark features.
# The "hand" column is kept in the CSV for analysis,
# but is NOT used for model training.

feature_names = [f"f{i}" for i in range(63)]

X = df[feature_names]

# Gesture that the model needs to predict
y = df["label"]


# --------------------------------
# Train-test split
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# --------------------------------
# Dataset information
# --------------------------------

print("Total samples:", len(X))
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nTesting class distribution:")
print(y_test.value_counts())


# --------------------------------
# Create Random Forest model
# --------------------------------

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)


# --------------------------------
# Train model
# --------------------------------

print("\nTraining model...")

model.fit(X_train, y_train)

print("Model training completed!")


# --------------------------------
# Save trained model
# --------------------------------

MODEL_FILE = "gesture_model.pkl"

joblib.dump(model, MODEL_FILE)

print("Model saved as gesture_model.pkl")


# --------------------------------
# Make predictions on test data
# --------------------------------

y_pred = model.predict(X_test)

print("\nPredictions completed!")


# --------------------------------
# Accuracy
# --------------------------------

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\nAccuracy:", accuracy)
print(
    "Accuracy percentage:",
    accuracy * 100,
    "%"
)


# --------------------------------
# Classification report
# --------------------------------

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred
    )
)


# --------------------------------
# Confusion matrix
# --------------------------------

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        y_pred
    )
)


# --------------------------------
# Show class order
# --------------------------------

print("\nClass order used in confusion matrix:")

print(model.classes_)