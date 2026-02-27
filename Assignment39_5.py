import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

df = pd.read_csv("student_performance_ml.csv")

X = df[["StudyHours" ,"Attendance" , "PreviousScore" , "AssignmentsCompleted" ,"SleepHours"]]

y = df["FinalResult"]

X_train , X_test , y_train , y_test = train_test_split(X ,y, test_size = 0.2 , random_state = 42)

model = DecisionTreeClassifier()

model.fit(X_train,y_train)

y_predict = model.predict(X_test)

traning_accuracy = model.score(X_train,y_train)
print("Training Accuracy  : " , traning_accuracy*100)

testing_accuracy = model.score(X_test,y_test)
print("Testing Accuracy : " , testing_accuracy*100)

## Both Accuracy are 100% so the model is neither overfitting nor underfitting