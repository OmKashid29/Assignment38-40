import pandas as pd
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv("student_performance_ml.csv")

X = df[["StudyHours", "Attendance", "PreviousScore",
        "AssignmentsCompleted", "SleepHours"]]

y = df["FinalResult"]

model = DecisionTreeClassifier(random_state=42)
model.fit(X, y)

print("Model Trained Successfully!\n")

new_students = pd.DataFrame({
    "StudyHours": [6, 3, 8, 4, 7],
    "Attendance": [85, 60, 92, 70, 88],
    "PreviousScore": [66, 50, 80, 55, 75],
    "AssignmentsCompleted": [7, 2, 9, 3, 8],
    "SleepHours": [7, 5, 8, 6, 7]
})

predictions = model.predict(new_students)

new_students["PredictedResult"] = predictions

new_students["PredictedResult"] = new_students["PredictedResult"].map({
    1: "PASS",
    0: "FAIL"
})

print("Predictions for 5 New Students:\n")
print(new_students)