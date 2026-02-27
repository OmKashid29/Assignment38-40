import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix , ConfusionMatrixDisplay
import matplotlib.pyplot as plt

df = pd.read_csv("student_performance_ml.csv")

X = df[["StudyHours" ,"Attendance" , "PreviousScore" , "AssignmentsCompleted" ,"SleepHours"]]

y = df["FinalResult"]

X_train , X_test , y_train , y_test = train_test_split(X ,y, test_size = 0.2 , random_state = 42)

model = DecisionTreeClassifier()

model.fit(X_train,y_train)

y_predict = model.predict(X_test)

cm = confusion_matrix(y_test,y_predict)
print("Confusion Matrix : " , cm)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()

plt.title("Confusion Matrix")
plt.show()

# True Positive (TP)
# Student actually passed
# Model predicted pass
# Correct prediction for Pass class.

# True Negative (TN)
# Student actually failed
# Model predicted fail
# Correct prediction for Fail class.

#False Positive (FP)
# Student actually failed
# Model predicted pass
# Model incorrectly predicted pass.

# False Negative (FN)
# Student actually passed
# Model predicted fail
# Model incorrectly predicted fail.