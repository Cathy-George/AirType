import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

DATA_FILE = "gesture_data.csv"
MODEL_FILE = "gesture_model.pkl"

# Load dataset
df = pd.read_csv(DATA_FILE)

X = df.drop("label", axis=1)
y = df["label"]

# Use the same split as training
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Load the saved model
model = joblib.load(MODEL_FILE)

print("Model loaded successfully!")

# Predict using the loaded model
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)
print("Accuracy percentage:", accuracy * 100, "%")