
import pandas as pd
import joblib

from rule_engine import analyze_health_risk

print("\nNEUROLOGIC AI - ML + RULE INTEGRATION")
print("--------------------------------------")

# Load trained ML model
model = joblib.load("models/best_random_forest.pkl")

# Load test data
X_test = pd.read_csv("data/processed/X_test.csv")

# Select one patient record
patient = X_test.iloc[0]

# ML Prediction
prediction = model.predict(
    pd.DataFrame([patient])
)[0]

probability = model.predict_proba(
    pd.DataFrame([patient])
)[0][1]

# Rule-Based Analysis
patient_data = patient.to_dict()
rule_result = analyze_health_risk(patient_data)

# Display Results
print("\nML MODEL RESULT")
print("Prediction:", prediction)
print("Diabetes Risk Probability:", round(probability * 100, 2), "%")

print("\nRULE ENGINE RESULT")
print("Risk Score:", rule_result["risk_score"])
print("Risk Level:", rule_result["risk_level"])

print("\nTRIGGERED RULES:")
for rule in rule_result["triggered_rules"]:
    print("-", rule)

print("\nINTEGRATION COMPLETED!")
