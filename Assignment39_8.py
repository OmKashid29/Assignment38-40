# ------------------------------------------------------------
# Student Performance Analysis using Decision Tree
# ------------------------------------------------------------


# Import Required Libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score , confusion_matrix ,ConfusionMatrixDisplay

Dataset = "student_performance_ml.csv"

# Dataset Loading
df = pd.read_csv(Dataset)
print("Dataset Loaded Successfully\n")

# Data Analysis
print("\nFirst five records :\n " , df.head())

print("\nData Types :\n " )
print(df.dtypes)

print("\nShape of Dataset : " , df.shape)

print("\nList of Columns  : " , list(df.columns))

print("\nMissing Values per column :\n ")
print(df.isnull().sum())

print("\nNumber of Students Passed : " , df[df["FinalResult"] == 1].shape[0] )
print("Number of Students Failed : " , df[df["FinalResult"]   == 0].shape[0] )

print("\nStatical Report : \n")
print(df.describe())

# Visualization (Histogram of Study Hours)
plt.hist(df["StudyHours"] , bins = 10 , color = "skyblue" , edgecolor = "black")
plt.title("Histogram of StudyHours")
plt.xlabel("StudyHours")
plt.ylabel("Number of Students")
plt.show()


# Train-Test Split
X = df[["StudyHours" , "Attendance" , "PreviousScore" , "AssignmentsCompleted" , "SleepHours"]]

y = df["FinalResult"]

X_train , X_test , y_train , y_test = train_test_split(X , y , test_size = 0.2 , random_state = 42 )

# Model Training
model = DecisionTreeClassifier(random_state = 42)
model.fit(X_train,y_train)
print("\nModel Trained Successfully")


# Prediction (For Test Data)
y_predict = model.predict(X_test)


# Accuracy Calculation
accuracy = accuracy_score(y_predict,y_test)
print("\nAccuracy : " , accuracy*100)


# Confusion Matrix Generation
cm = confusion_matrix(y_predict,y_test)
disp = ConfusionMatrixDisplay(confusion_matrix = cm)
disp.plot()
plt.title("Confusion Matrix")
plt.show()


print("\nConclusion :")
print("The Decision Tree model was trained and evaluated successfully.")
print("Model performance is measured using accuracy and confusion matrix.")