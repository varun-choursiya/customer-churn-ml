import pandas as pd

DATA_PATH = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"

df = pd.read_csv(DATA_PATH)

print("\nDataframe shape:", df.shape)

print("\nDataframe info:")
print(df.info())

print("\n First 5 rows:")
print(df.head())

print("\n Missing values:")
print(df.isnull().sum())

print("\n Unique values in each column:")
for column in df.columns:
    unique_values = df[column].nunique()
    print(f"{column}: {unique_values} unique values")

print("Target Distribution:")
print(df['Churn'].value_counts())

print("\n Summary statistics:")
print(df.describe())