
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Load dataset
df = pd.read_csv("heart.csv")

# Selected features
NUMERIC = [
    "Cholesterol",
    "RestingBP"
]

CATEGORICAL = [
    "RestingECG"
]

# Handle invalid zero values
df["Cholesterol"] = df["Cholesterol"].replace(0, float("nan"))
df["RestingBP"] = df["RestingBP"].replace(0, float("nan"))

# Input and target
X = df[NUMERIC + CATEGORICAL]
y = df["HeartDisease"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# Numeric preprocessing
numeric = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])

# Categorical preprocessing
categorical = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("encode", OneHotEncoder(handle_unknown="ignore")),
])

# Preprocessing
preprocess = ColumnTransformer([
    ("numeric", numeric, NUMERIC),
    ("categorical", categorical, CATEGORICAL),
])

# ML model
model = Pipeline([
    ("preprocess", preprocess),
    ("classifier", LogisticRegression(max_iter=1000)),
])

# Train model
model.fit(X_train, y_train)

# Prediction
predicted = model.predict(X_test)

# Evaluation
print(f"Accuracy:  {accuracy_score(y_test, predicted):.4f}")
print(f"Precision: {precision_score(y_test, predicted):.4f}")
print(f"Recall:    {recall_score(y_test, predicted):.4f}")
print(f"F1:        {f1_score(y_test, predicted):.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predicted, labels=[0, 1]))

# Save model
joblib.dump(model, "heart-disease-model.joblib")

print("\nSaved model: heart-disease-model.joblib")
