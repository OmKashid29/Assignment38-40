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

model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

correct = 0

for actual, predicted in zip(y_test, y_pred):
    if actual == predicted:
        correct += 1

manual_accuracy = correct / len(y_test)

print(f"Manual Accuracy: {manual_accuracy*100:.2f}%")

sklearn_accuracy = accuracy_score(y_test, y_pred)

print(f"Sklearn Accuracy: {sklearn_accuracy*100:.2f}%")

if manual_accuracy == sklearn_accuracy:
    print("Both accuracies match successfully!")
else:
    print("There is a difference in accuracies.")