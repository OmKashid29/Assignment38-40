import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    Border = ("-"*50)
    print(Border)
    #1
    df = pd.read_csv("student_performance_ml.csv")

    print("First 5 records : ")
    print(df.head())

    print("Last 5 records : ")
    print(df.tail())

    print("Number of row and columns are : ",df.shape)
    print("Column names are : ",list(df.columns))
    print("Data Type of each column is : ")
    print(df.dtypes)

    print(Border)

    #2
    Total_students = len(df)
    print("Total number of students in the data set : ",Total_students)

    Pass_students = len(df[df["FinalResult"] == 0])
    print("Number of pass students : ",Pass_students)

    Fail_students = len(df[df["FinalResult"] == 1])
    print("Number of failed students : ",Fail_students)

    print(Border)

    #3
    avg_study_hours = df["StudyHours"].mean()
    avg_attendance = df["Attendance"].mean()
    max_previous_score = df["PreviousScore"].max()
    min_sleep_hours = df["SleepHours"].min()
    
    print("Average Study Hours :", avg_study_hours)
    print("Average Attendance :", avg_attendance)
    print("Maximum Previous Score :", max_previous_score)
    print("Minimum Sleep Hours :", min_sleep_hours)

    print(Border)

    #4
    print(df["FinalResult"].value_counts())
    percentage_pass = (Pass_students / Total_students ) * 100
    print("Percentage of pass students : ",percentage_pass)

    percentage_fail = (Fail_students / Total_students ) * 100
    print("Percentage of fail students : ",percentage_fail)

    print(Border)

    #5

    #6
    sns.histplot(df["StudyHours"])
    plt.show()

    #7
    for result in df["FinalResult"].unique():
        subset = df[df["FinalResult"] == result]
        plt.scatter(subset["StudyHours"],
                    subset["PreviousScore"],
                    label = result) 

    plt.legend()        
    plt.xlabel("Study Hours")
    plt.ylabel("Previous Score")
    plt.show()

    #8
    sns.boxplot(x=df["Attendance"])

    plt.show()

    #9
    for result in df["FinalResult"].unique():
        subset = df[df["FinalResult"] == result]
        plt.scatter(subset["AssignmentsCompleted"],
                    subset["FinalResult"],
                    label = result) 

    plt.legend()        
    plt.xlabel("AssignmentsCompleted")
    plt.ylabel("FinalResult")
    plt.title("AssignmentsCompleted Vs FinalResult ")
    plt.show()

    #10
    
    plt.figure()
    plt.scatter(df["Attendance"], df["FinalResult"])

    plt.xlabel("Attendance")
    plt.ylabel("Final Result (0 = Fail, 1 = Pass)")
    plt.title("Relationship Between Attendance and Result")
    plt.show()




    
if __name__=="__main__":
    main()