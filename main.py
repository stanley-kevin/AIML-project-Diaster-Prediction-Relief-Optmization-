# import pandas as pd
# import numpy as np

# df = pd.read_excel("assets/AIML dataset.xlsx")

# # print("Head:", df.head())
# # print("Info:", df.info())
# # print("Description:", df.describe())

# print("Missing values per column:\n", df.isnull().sum())

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_excel("assets/AIML dataset.xlsx")
df_mdl = df.drop(columns=["report_id", "state_code", "district_code", "date"])

for col in df_mdl.select_dtypes(include=[np.number]).columns:
    df_mdl[col] = df_mdl[col].fillna(df_mdl[col].mean())

for col in df_mdl.select_dtypes(include=["object"]).columns:
    df_mdl[col] = df_mdl[col].fillna(df_mdl[col].mode()[0])

df_mdl = pd.get_dummies(
    df_mdl,
    columns=["state_name", "district_name", "hazard_type", "predicted_severity"],
    drop_first=True
)

X = df_mdl.drop(columns=["predicted_risk_score"])
y = df_mdl["predicted_risk_score"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Preprocessing completed")

print("Missing values: ", df.isnull().sum())

print("Data types:\n", df.dtypes)

print(df)