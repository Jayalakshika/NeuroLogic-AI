
from rule_engine import analyze_health_risk

patient = {
    "HighBP": 1,
    "HighChol": 1,
    "BMI": 32,
    "GenHlth": 4,
    "PhysActivity": 0
}

result = analyze_health_risk(patient)

print("\nNEUROLOGIC AI - RULE ENGINE")
print("----------------------------")
print("Risk Score:", result["risk_score"])
print("Risk Level:", result["risk_level"])
print("Triggered Rules:")

for rule in result["triggered_rules"]:
    print("-", rule)
