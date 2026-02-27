import pandas as pd
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv("student_performance_ml.csv")

X = df[["StudyHours" ,"Attendance" , "PreviousScore" , "AssignmentsCompleted" ,"SleepHours"]]

y = df["FinalResult"]

model = DecisionTreeClassifier()

model.fit(X,y)

new_student = pd.DataFrame([[6,85,66,7,7]] , columns = ["StudyHours" ,"Attendance" , "PreviousScore" , "AssignmentsCompleted" ,"SleepHours"]) 

prediction = model.predict(new_student)

if(prediction[0] == 1):
    print("Student will PASS")

else:
    print("Student will FAIL")

    ## The Student will PASS