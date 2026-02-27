import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

df = pd.read_csv("student_performance_ml.csv")

X = df[["StudyHours", "Attendance"]]

y = df["FinalResult"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model_small = DecisionTreeClassifier(random_state=42)
model_small.fit(X_train, y_train)

y_pred_small = model_small.predict(X_test)

small_accuracy = accuracy_score(y_test, y_pred_small)

print(f"Testing Accuracy (StudyHours + Attendance only): {small_accuracy*100:.2f}%")

## Yes, the model is still performing well