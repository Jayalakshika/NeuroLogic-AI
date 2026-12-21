
from flask import Flask, render_template, request, make_response, redirect
import pandas as pd
import joblib
import sys
import sqlite3
import json
from pathlib import Path
from io import BytesIO
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

app = Flask(__name__)

# PROJECT PATHS
BASE_DIR = Path(__file__).resolve().parent.parent

# IMPORT REASONING ENGINE
sys.path.insert(0, str(BASE_DIR / "src" / "reasoning"))
from rule_engine import analyze_health_risk

# IMPORT DATABASE
from database import DB_PATH, create_database

# LOAD ML MODEL
model = joblib.load(
    BASE_DIR / "models" / "best_random_forest.pkl"
)

# GET FEATURE ORDER
X_train = pd.read_csv(
    BASE_DIR / "data" / "processed" / "X_train.csv",
    nrows=1
)

feature_columns = X_train.columns.tolist()

# CREATE DATABASE
create_database()


# HOME PAGE
@app.route("/")
def home():
    return render_template("index.html")


# DASHBOARD PAGE
@app.route("/dashboard")
def dashboard():

    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    cursor.execute("SELECT COUNT(*) FROM patient_records")
    total_records = cursor.fetchone()[0]

    cursor.execute("""
        SELECT COUNT(*) FROM patient_records
        WHERE prediction = 1
    """)
    positive = cursor.fetchone()[0]

    cursor.execute("""
        SELECT COUNT(*) FROM patient_records
        WHERE prediction = 0
    """)
    negative = cursor.fetchone()[0]

    cursor.execute("""
        SELECT risk_level, COUNT(*)
        FROM patient_records
        GROUP BY risk_level
    """)
    risk_data = dict(cursor.fetchall())

    cursor.execute("""
        SELECT id, patient_name, prediction,
               probability, risk_level, created_at
        FROM patient_records
        ORDER BY id DESC
        LIMIT 5
    """)
    recent_records = cursor.fetchall()

    connection.close()

    return render_template(
        "dashboard.html",
        total_records=total_records,
        positive=positive,
        negative=negative,
        risk_data=risk_data,
        recent_records=recent_records
    )


# PREDICTION PAGE
@app.route("/prediction")
def prediction():
    return render_template("prediction.html")


# ML + RULE PREDICTION
@app.route("/predict", methods=["POST"])
def predict():

    patient_name = request.form["patient_name"].strip()

    patient_data = {}

    for feature in feature_columns:
        patient_data[feature] = float(request.form[feature])

    input_data = pd.DataFrame(
        [patient_data],
        columns=feature_columns
    )

    # ML PREDICTION
    prediction_result = int(model.predict(input_data)[0])

    probability = float(
        model.predict_proba(input_data)[0][1]
    ) * 100

    # RULE-BASED ANALYSIS
    rule_result = analyze_health_risk(patient_data)

    # SAVE PATIENT RECORD
    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO patient_records
        (
            patient_name,
            health_data,
            prediction,
            probability,
            risk_score,
            risk_level,
            triggered_rules
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        patient_name,
        json.dumps(patient_data),
        prediction_result,
        round(probability, 2),
        rule_result["risk_score"],
        rule_result["risk_level"],
        json.dumps(rule_result["triggered_rules"])
    ))

    record_id = cursor.lastrowid

    connection.commit()
    connection.close()

    return render_template(
        "result.html",
        patient_name=patient_name,
        record_id=record_id,
        prediction=prediction_result,
        probability=round(probability, 2),
        rule_result=rule_result
    )


# PATIENT HISTORY PAGE
@app.route("/history")
def history():

    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    cursor.execute("""
        SELECT id, patient_name, prediction,
               probability, risk_level, created_at
        FROM patient_records
        ORDER BY id DESC
    """)

    records = cursor.fetchall()
    connection.close()

    return render_template(
        "history.html",
        records=records
    )


# SEARCH PATIENT PAGE
@app.route("/search")
def search_patient():
    return render_template("search.html")


# SEARCH PATIENT RESULT
@app.route("/search-result", methods=["POST"])
def search_result():

    patient_name = request.form["patient_name"].strip()

    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    cursor.execute("""
        SELECT id, patient_name, health_data,
               prediction, probability,
               risk_score, risk_level,
               triggered_rules, created_at
        FROM patient_records
        WHERE patient_name LIKE ?
        ORDER BY id DESC
    """, (f"%{patient_name}%",))

    records = cursor.fetchall()
    connection.close()

    patient_records = []

    for record in records:
        patient_records.append({
            "id": record[0],
            "name": record[1],
            "health_data": json.loads(record[2]),
            "prediction": record[3],
            "probability": record[4],
            "risk_score": record[5],
            "risk_level": record[6],
            "triggered_rules": json.loads(record[7]),
            "created_at": record[8]
        })

    return render_template(
        "search_result.html",
        records=patient_records,
        search_name=patient_name
    )

# DELETE PATIENT RECORD
@app.route("/delete-patient/<int:patient_id>", methods=["POST"])
def delete_patient(patient_id):

    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    cursor.execute("""
        DELETE FROM patient_records
        WHERE id = ?
    """, (patient_id,))

    connection.commit()
    connection.close()

    return redirect("/history")

# VIEW FULL PATIENT DETAILS
@app.route("/patient-details/<int:patient_id>")
def patient_details(patient_id):

    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    cursor.execute("""
        SELECT patient_name, health_data, prediction,
               probability, risk_score, risk_level,
               triggered_rules, created_at
        FROM patient_records
        WHERE id = ?
    """, (patient_id,))

    record = cursor.fetchone()
    connection.close()

    if record is None:
        return "Patient record not found", 404

    patient = {
        "name": record[0],
        "health_data": json.loads(record[1]),
        "prediction": record[2],
        "probability": record[3],
        "risk_score": record[4],
        "risk_level": record[5],
        "triggered_rules": json.loads(record[6]),
        "created_at": record[7]
    }

    return render_template(
        "patient_details.html",
        patient=patient,
        patient_id=patient_id
    )


# DOWNLOAD PATIENT PDF REPORT
@app.route("/download/<int:patient_id>")
def download_report(patient_id):

    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    cursor.execute("""
        SELECT patient_name, health_data, prediction,
               probability, risk_score, risk_level,
               triggered_rules, created_at
        FROM patient_records
        WHERE id = ?
    """, (patient_id,))

    record = cursor.fetchone()
    connection.close()

    if record is None:
        return "Patient record not found", 404

    patient_name = record[0]
    health_data = json.loads(record[1])
    prediction = record[2]
    probability = record[3]
    risk_score = record[4]
    risk_level = record[5]
    triggered_rules = json.loads(record[6])
    created_at = record[7]

    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)

    width, height = A4
    y = height - 60

    pdf.setFont("Helvetica-Bold", 20)
    pdf.drawString(50, y, "NeuroLogic AI")
    y -= 35

    pdf.setFont("Helvetica-Bold", 15)
    pdf.drawString(50, y, "Patient Prediction Report")
    y -= 35

    pdf.setFont("Helvetica", 11)

    details = [
        f"Patient Name: {patient_name}",
        f"Date: {created_at}",
        f"Prediction: {'Positive' if prediction == 1 else 'Negative'}",
        f"Probability: {probability}%",
        f"Risk Score: {risk_score}",
        f"Risk Level: {risk_level}",
        "",
        "Health Details:"
    ]

    for item in details:
        pdf.drawString(50, y, item)
        y -= 22

    for feature, value in health_data.items():

        if y < 60:
            pdf.showPage()
            y = height - 60
            pdf.setFont("Helvetica", 11)

        pdf.drawString(50, y, f"{feature}: {value}")
        y -= 20

    y -= 10

    if y < 100:
        pdf.showPage()
        y = height - 60

    pdf.setFont("Helvetica-Bold", 12)
    pdf.drawString(50, y, "Triggered Rules:")
    y -= 25

    pdf.setFont("Helvetica", 10)

    for rule in triggered_rules:

        if y < 50:
            pdf.showPage()
            y = height - 60
            pdf.setFont("Helvetica", 10)

        pdf.drawString(60, y, f"- {str(rule)[:90]}")
        y -= 20

    pdf.save()
    buffer.seek(0)

    response = make_response(buffer.getvalue())
    response.headers["Content-Type"] = "application/pdf"
    response.headers["Content-Disposition"] = (
        'attachment; filename="patient_report.pdf"'
    )

    return response


# RUN APPLICATION
if __name__ == "__main__":
    app.run(debug=True)
