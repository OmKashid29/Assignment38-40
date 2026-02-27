import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

df = pd.read_csv("student_performance_ml.csv")

df["PerformanceIndex"] = (df["StudyHours"] * 2) + df["Attendance"]

print("New Feature Added Successfully!\n")

X = df[["StudyHours", "Attendance", "PreviousScore",
        "AssignmentsCompleted", "SleepHours",
        "PerformanceIndex"]]

y = df["FinalResult"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
new_accuracy = accuracy_score(y_test, y_pred)

print(f"Testing Accuracy (with PerformanceIndex): {new_accuracy*100:.2f}%")

## Accuracy remains same (100%)