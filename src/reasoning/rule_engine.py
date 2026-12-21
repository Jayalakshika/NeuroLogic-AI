
def analyze_health_risk(patient):

    risk_score = 0
    triggered_rules = []

    # Rule 1: High Blood Pressure
    if patient["HighBP"] == 1:
        risk_score += 1
        triggered_rules.append("High Blood Pressure")

    # Rule 2: High Cholesterol
    if patient["HighChol"] == 1:
        risk_score += 1
        triggered_rules.append("High Cholesterol")

    # Rule 3: High BMI
    if patient["BMI"] >= 30:
        risk_score += 1
        triggered_rules.append("High BMI")

    # Rule 4: Poor General Health
    if patient["GenHlth"] >= 4:
        risk_score += 1
        triggered_rules.append("Poor General Health")

    # Rule 5: No Physical Activity
    if patient["PhysActivity"] == 0:
        risk_score += 1
        triggered_rules.append("No Physical Activity")

    # Risk Category
    if risk_score >= 4:
        risk_level = "High"

    elif risk_score >= 2:
        risk_level = "Moderate"

    else:
        risk_level = "Low"

    return {
        "risk_score": risk_score,
        "risk_level": risk_level,
        "triggered_rules": triggered_rules
    }
