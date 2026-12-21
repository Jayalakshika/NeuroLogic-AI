
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Load dataset
df = pd.read_csv("data/raw/diabetes_dataset.csv")

# Create output folder
output = Path("results/eda")
output.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

# 1. Diabetes Distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Diabetes_binary")
plt.title("Diabetes Class Distribution")
plt.xlabel("Diabetes (0 = No, 1 = Yes)")
plt.ylabel("Number of Records")
plt.savefig(output / "diabetes_distribution.png")
plt.close()

# 2. BMI Distribution
plt.figure(figsize=(7, 5))
sns.histplot(data=df, x="BMI", bins=30, kde=True)
plt.title("BMI Distribution")
plt.xlabel("BMI")
plt.savefig(output / "bmi_distribution.png")
plt.close()

# 3. Age Category Distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Age")
plt.title("Age Category Distribution")
plt.xlabel("Age Category")
plt.ylabel("Number of Records")
plt.savefig(output / "age_distribution.png")
plt.close()

# 4. Correlation Heatmap
plt.figure(figsize=(14, 10))
sns.heatmap(df.corr(), cmap="coolwarm", center=0)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(output / "correlation_heatmap.png")
plt.close()

print("EDA ANALYSIS COMPLETED!")
print("All visualizations saved in:", output)
