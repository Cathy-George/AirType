import pandas as pd

DATA_FILE = "gesture_data.csv"

df = pd.read_csv(DATA_FILE)

print("\n===== DATASET INFORMATION =====")

print("Dataset shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nGesture distribution:")
print(df["label"].value_counts())

print("\nHand distribution:")
print(df["hand"].value_counts())

print("\nGesture + Hand distribution:")
print(
    pd.crosstab(
        df["label"],
        df["hand"]
    )
)

print("\nMissing values:")
print(df.isnull().sum().sum())

print("\nNumber of ML features:")
print(len([col for col in df.columns if col.startswith("f")]))

print("\nUnique gestures:")
print(df["label"].unique())

print("\nUnique hands:")
print(df["hand"].unique())

print("\nFirst 5 rows:")
print(df.head())