
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
from pathlib import Path

print("Starting SHAP Explainability Analysis...")

# Load trained model
model = joblib.load("models/best_random_forest.pkl")

# Load test dataset
X_test = pd.read_csv("data/processed/X_test.csv")

# Select sample records for explanation
sample = X_test.sample(n=500, random_state=42)

# Create SHAP explainer
explainer = shap.TreeExplainer(model)

# Calculate SHAP values
shap_values = explainer.shap_values(sample)

# Handle binary classification output
if isinstance(shap_values, list):
    values = shap_values[1]
elif len(shap_values.shape) == 3:
    values = shap_values[:, :, 1]
else:
    values = shap_values

# Create output folder
output = Path("results/shap")
output.mkdir(parents=True, exist_ok=True)

# SHAP Summary Plot
shap.summary_plot(
    values,
    sample,
    show=False
)

plt.title("SHAP Feature Impact Analysis")
plt.tight_layout()
plt.savefig(output / "shap_summary.png", bbox_inches="tight")
plt.close()

# SHAP Bar Plot
shap.summary_plot(
    values,
    sample,
    plot_type="bar",
    show=False
)

plt.title("SHAP Feature Importance")
plt.tight_layout()
plt.savefig(output / "shap_importance.png", bbox_inches="tight")
plt.close()

print("\nSHAP ANALYSIS COMPLETED!")
print("SHAP visualizations saved successfully!")
