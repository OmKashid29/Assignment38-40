import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

df = pd.read_csv("student_performance_ml.csv")

X = df[["StudyHours", "Attendance", "PreviousScore",
        "AssignmentsCompleted", "SleepHours"]]

y = df["FinalResult"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model0 = DecisionTreeClassifier(random_state=0)
model0.fit(X_train, y_train)
pred0 = model0.predict(X_test)
acc0 = accuracy_score(y_test, pred0)

model10 = DecisionTreeClassifier(random_state=10)
model10.fit(X_train, y_train)
pred10 = model10.predict(X_test)
acc10 = accuracy_score(y_test, pred10)

model42 = DecisionTreeClassifier(random_state=42)
model42.fit(X_train, y_train)
pred42 = model42.predict(X_test)
acc42 = accuracy_score(y_test, pred42)

print(f"Testing Accuracy (random_state=0):  {acc0*100:.2f}%")
print(f"Testing Accuracy (random_state=10): {acc10*100:.2f}%")
print(f"Testing Accuracy (random_state=42): {acc42*100:.2f}%")

## No the result does not change