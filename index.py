import pandas as pd
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
import pickle

df = pd.read_csv("./Student-Pass-Fail-Data.csv")
print(df.head())
print(df.info())
print(df.tail())

X = df[["Self_Study_Daily", "Tution_Monthly"]]
Y = df["Pass_Or_Fail"]

X_train, X_test, Y_train, Y_test = train_test_split(
    X,Y, test_size=0.20, random_state=42
)

model = make_pipeline(
    StandardScaler(),
    LogisticRegression()
)
model.fit(X_train, Y_train)

y_pred = model.predict(X_test)
print(f"Accuray Score = {accuracy_score(Y_test,y_pred):.2f}")

new_student = pd.DataFrame(
    {
        "Self_Study_Daily": [10],
        "Tution_Monthly":[20],
    }
)
pred = model.predict(new_student)
if(pred == 1):
    print("Pass")
else:
    print("Fail")

with open("Student_result.pkl", "wb") as file:
    pickle.dump(model, file)
print("Model Saved Successfully")

with open("Student_result.pkl", "rb") as file:
    loaded_model = pickle.load(file)
print("Model loaded successfully")

loaded_pred = loaded_model.predict(X_test)
print(loaded_pred[:10])
comparison = pd.DataFrame({
    "Actual_result": Y_test.values,
    "Original_Model" : model.predict(X_test),
    "Pickel_Model" : loaded_pred
});
print(comparison.head(10))