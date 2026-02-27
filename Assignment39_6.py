import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

df = pd.read_csv("student_performance_ml.csv")

X = df[["StudyHours" ,"Attendance" , "PreviousScore" , "AssignmentsCompleted" ,"SleepHours"]]

y = df["FinalResult"]

X_train , X_test , y_train , y_test = train_test_split(X ,y, test_size = 0.2 , random_state = 42)

model1 = DecisionTreeClassifier(max_depth = 1 , random_state = 42)
model1.fit(X_train,y_train)
pred1 = model1.predict(X_test)
acc1  = accuracy_score(pred1,y_test)
print("Testing Accuracy of model1 : " , acc1*100)

model2 = DecisionTreeClassifier(max_depth = 3 , random_state = 42)
model2.fit(X_train,y_train)
pred2 = model2.predict(X_test)
acc2  = accuracy_score(pred2,y_test)
print("Testing Accuracy of model2 : " , acc2*100)

model3 = DecisionTreeClassifier(max_depth = None , random_state = 42)
model3.fit(X_train,y_train)
pred3 = model3.predict(X_test)
acc3  = accuracy_score(pred3,y_test)
print("Testing Accuracy of model3 : " , acc3*100)


##The testing accuracy remains almost the same for all values of max_depth.
# This indicates that the dataset is simple and can be classified easily even with a shallow tree.