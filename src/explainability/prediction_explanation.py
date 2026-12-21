
import pandas as pd
import joblib
import shap

print("NEUROLOGIC AI - PREDICTION EXPLANATION")
print("--------------------------------------")

# Load trained model
model = joblib.load("models/best_random_forest.pkl")

# Load test data
X_test = pd.read_csv("data/processed/X_test.csv")

# Select one sample
patient = X_test.iloc[[0]]

# Predict
prediction = model.predict(patient)[0]
probability = model.predict_proba(patient)[0][1]

# SHAP explanation
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(patient)

# Handle binary classification output
if isinstance(shap_values, list):
    values = shap_values[1][0]
elif len(shap_values.shape) == 3:
    values = shap_values[0, :, 1]
else:
    values = shap_values[0]

# Display results
print("\nPREDICTION RESULT")
print("Prediction:", prediction)
print("Probability:", round(probability * 100, 2), "%")

print("\nTOP CONTRIBUTING FEATURES")

feature_impact = pd.DataFrame({
    "Feature": patient.columns,
    "SHAP_Value": values
})

feature_impact["Absolute_Impact"] = (
    feature_impact["SHAP_Value"].abs()
)

feature_impact = feature_impact.sort_values(
    by="Absolute_Impact",
    ascending=False
)

print(feature_impact[
    ["Feature", "SHAP_Value"]
].head(5).to_string(index=False))

print("\nEXPLANATION GENERATED SUCCESSFULLY!")
