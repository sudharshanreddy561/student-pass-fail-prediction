# Student Pass/Fail Prediction using ML
# Author: Sudharshan

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("students.csv")

X = data[["hours_studied", "attendance"]]
y = data["passed"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Test accuracy
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", accuracy)

# Predict for new student
new_student = [[6, 72]]  # hours studied, attendance
result = model.predict(new_student)

if result[0] == 1:
    print("Prediction: PASS ✅")
else:
    print("Prediction: FAIL ❌")
