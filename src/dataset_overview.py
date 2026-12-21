
import pandas as pd

df = pd.read_csv("data/raw/diabetes_dataset.csv")

print("DATASET SHAPE:")
print(df.shape)

print("\nCOLUMN NAMES:")
print(df.columns.tolist())

print("\nDATA TYPES:")
print(df.dtypes)

print("\nMISSING VALUES:")
print(df.isnull().sum())

print("\nDUPLICATE RECORDS:")
print(df.duplicated().sum())

print("\nFIRST 5 RECORDS:")
print(df.head())

print("\nTARGET DISTRIBUTION:")
print(df["Diabetes_binary"].value_counts())
