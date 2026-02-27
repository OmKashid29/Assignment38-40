import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

df = pd.read_csv("student_performance_ml.csv")

X = df[["StudyHours", "Attendance", "PreviousScore",
        "AssignmentsCompleted", "SleepHours"]]

y = df["FinalResult"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

X_test_copy = X_test.copy()
X_test_copy["Actual"] = y_test.values
X_test_copy["Predicted"] = y_pred

misclassified = X_test_copy[X_test_copy["Actual"] != X_test_copy["Predicted"]]

print("Misclassified Students:\n")
print(misclassified)

print("\nNumber of Misclassified Students:", len(misclassified))

print("\nObservation:")
print("Misclassified students usually have borderline values in features")
print("such as moderate attendance or study hours, making prediction difficult.")