import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# -------------------------------
# Q1. Load Dataset & Preprocessing
# -------------------------------

df = pd.read_csv("dataset/heart.csv")

print("First 10 Rows")
print(df.head(10))

print("\nShape of Dataset")
print(df.shape)

print("\nColumn Names")
print(df.columns)

print("\nDataset Information")
df.info()

print("\nMissing Values")
print(df.isnull().sum())

print("\nDuplicate Rows")
print(df.duplicated().sum())

df = df.drop_duplicates()

print("\nShape After Removing Duplicates")
print(df.shape)

numerical_columns = df.select_dtypes(include=["number"]).columns
categorical_columns = df.select_dtypes(include=["object"]).columns

print("\nNumerical Columns")
print(numerical_columns)

print("\nCategorical Columns")
print(categorical_columns)

# One Hot Encoding
df = pd.get_dummies(df, columns=categorical_columns, drop_first=True)

print("\nEncoded Dataset")
print(df.head())

# Features and Target
X = df.drop("HeartDisease", axis=1)
y = df["HeartDisease"]

print("\nFeatures Shape :", X.shape)
print("Target Shape :", y.shape)

# -------------------------------
# Q2. Train Test Split
# -------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Data Shape :", X_train.shape)
print("Testing Data Shape :", X_test.shape)

# -------------------------------
# Q3. Logistic Regression
# -------------------------------

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

print("\nModel Trained Successfully")

# -------------------------------
# Q4. Prediction
# -------------------------------

y_pred = model.predict(X_test)

print("\nPredicted Values")
print(y_pred)

print("\nActual Values")
print(y_test.values)

comparison = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

print("\nActual vs Predicted")
print(comparison.head(20))

# -------------------------------
# Q5. Confusion Matrix
# -------------------------------

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix")
print(cm)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)

disp.plot(cmap="Blues")

plt.title("Confusion Matrix")
plt.show()

# -------------------------------
# Q6. Evaluation Metrics
# -------------------------------

print("\nAccuracy Score")
print(accuracy_score(y_test, y_pred))

print("\nPrecision Score")
print(precision_score(y_test, y_pred))

print("\nRecall Score")
print(recall_score(y_test, y_pred))

print("\nF1 Score")
print(f1_score(y_test, y_pred))

print("\nClassification Report")
print(classification_report(y_test, y_pred))

# -------------------------------
# Q7. Save Model
# -------------------------------

joblib.dump(model, "models/heart_model.pkl")
joblib.dump(X.columns.tolist(), "models/columns.pkl")

print("\nModel Saved Successfully")

# -------------------------------
# Q8. Load Model & Test
# -------------------------------

loaded_model = joblib.load("models/heart_model.pkl")

columns = joblib.load("models/columns.pkl")

sample = X.iloc[[0]]

prediction = loaded_model.predict(sample)

print("\nSample Prediction")

if prediction[0] == 1:
    print("Heart Disease Detected")
else:
    print("No Heart Disease Detected")

print("\nAssignment 22 Completed Successfully")