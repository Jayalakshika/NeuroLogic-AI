
import pandas as pd
from pathlib import Path

df = pd.read_csv("data/raw/diabetes_dataset.csv")

output = Path("reports")
output.mkdir(exist_ok=True)

report = []

report.append("NEUROLOGIC AI - EDA INSIGHTS")
report.append("=" * 45)

report.append(f"\nTotal Records: {len(df)}")
report.append(f"Total Features: {df.shape[1] - 1}")

report.append("\n--- TARGET DISTRIBUTION ---")
report.append(str(df["Diabetes_binary"].value_counts()))
report.append(str(df["Diabetes_binary"].value_counts(normalize=True) * 100))

report.append("\n--- BMI STATISTICS ---")
report.append(str(df["BMI"].describe()))

report.append("\n--- AGE CATEGORY ANALYSIS ---")
report.append(str(df.groupby("Age")["Diabetes_binary"].mean() * 100))

report.append("\n--- HEALTH FACTOR ANALYSIS ---")

for col in ["HighBP", "HighChol", "Smoker",
            "PhysActivity", "HeartDiseaseorAttack"]:

    result = df.groupby(col)["Diabetes_binary"].mean() * 100

    report.append(f"\n{col}:")
    report.append(str(result))

report.append("\n--- CORRELATION WITH TARGET ---")

correlation = df.corr()["Diabetes_binary"].sort_values(
    ascending=False
)

report.append(str(correlation))

report_text = "\n".join(report)

file_path = output / "eda_insights.txt"
file_path.write_text(report_text)

print(report_text)
print("\nInsights report saved successfully!")
