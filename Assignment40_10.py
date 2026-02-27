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

model = DecisionTreeClassifier(max_depth=None, random_state=42)
model.fit(X_train, y_train)

train_pred = model.predict(X_train)
training_accuracy = accuracy_score(y_train, train_pred)

test_pred = model.predict(X_test)
testing_accuracy = accuracy_score(y_test, test_pred)

print(f"Training Accuracy: {training_accuracy*100:.2f}%")
print(f"Testing Accuracy: {testing_accuracy*100:.2f}%")

# The training and testing accuracy are both 100%, which indicates that the model perfectly classifies both training and unseen test data.
# This suggests that the dataset may be simple and clearly separable, allowing the Decision Tree to generalize well without overfitting.