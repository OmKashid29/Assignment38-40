import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

df = pd.read_csv("student_performance_ml.csv")

X = df[["StudyHours" ,"Attendance" , "PreviousScore" , "AssignmentsCompleted" ,"SleepHours"]]

y = df["FinalResult"]

X_train , X_test , y_train , y_test = train_test_split(X ,y, test_size = 0.2 , random_state = 42)

model = DecisionTreeClassifier()

model.fit(X_train,y_train)

y_predict = model.predict(X_test)

accuracy = accuracy_score(y_predict,y_test)
print("Accuracy : " ,accuracy*100)