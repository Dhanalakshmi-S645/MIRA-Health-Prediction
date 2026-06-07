# ─────────────────────────────────────────────────────────────────────────────
# PROJECT : MIRA — Medical Intelligence Robotic Automation
# FILE    : app.py — Flask Backend
# AUTHOR  : Dhanalakshmi
# PURPOSE : REST API with SQLite database and ML model integration
# ─────────────────────────────────────────────────────────────────────────────

from flask      import Flask, request, jsonify, render_template
from flask_cors import CORS
import sqlite3
import pickle
import numpy as np
import pandas as pd
from google import genai

# ── initialise Flask app ──────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)

# ── Gemini API configuration ──────────────────────────────────────────────────
GEMINI_API_KEY = 'your_api_key_here'
gemini_client  = genai.Client(api_key=GEMINI_API_KEY)

# ── load ML model and scaler ──────────────────────────────────────────────────
with open('mira_model.pkl', 'rb') as f:
    ml_model = pickle.load(f)

with open('mira_scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

feature_names = pd.read_csv('feature_names.csv')['feature'].tolist()

print("ML model loaded successfully")
print("Scaler loaded successfully")
print("Gemini API configured")

# ── database setup ────────────────────────────────────────────────────────────
DATABASE = 'mira_patients.db'

def get_db():
    # creates a connection to the database
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    # creates the patients table if it does not exist
    conn   = get_db()
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS patients (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name   TEXT      NOT NULL,
            dob         TEXT      NOT NULL,
            email       TEXT      NOT NULL,
            glucose     REAL      NOT NULL,
            haemoglobin REAL      NOT NULL,
            cholesterol REAL      NOT NULL,
            prediction  TEXT,
            remarks     TEXT,
            created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()
    print("Database initialised successfully")

# initialise database when app starts
init_db()


# ── helper functions ──────────────────────────────────────────────────────────

def prepare_features(glucose, haemoglobin, cholesterol):
    # converts raw patient input into the full feature set
    # that our ML model expects — same steps as Phase 2

    # glucose risk score
    if glucose < 100:
        glucose_risk = 0
    elif glucose < 126:
        glucose_risk = 1
    else:
        glucose_risk = 2

    # hba1c risk score — haemoglobin maps to HbA1c
    if haemoglobin < 5.7:
        hba1c_risk = 0
    elif haemoglobin < 6.5:
        hba1c_risk = 1
    else:
        hba1c_risk = 2

    # combined risk score
    combined_risk_score = glucose_risk + hba1c_risk

    # bmi risk — cholesterol used as bmi proxy
    if cholesterol < 18.5:
        bmi_risk = 0
    elif cholesterol < 25:
        bmi_risk = 1
    elif cholesterol < 30:
        bmi_risk = 2
    else:
        bmi_risk = 3

    # age category — default middle age
    age_category = 1

    # comorbidity score — default 0
    comorbidity_score = 0

    # age bmi interaction
    age_bmi_interaction = 40 * cholesterol

    # build feature dictionary in same order as training
    features = {
        'gender'              : 0,
        'age'                 : 40,
        'hypertension'        : 0,
        'heart_disease'       : 0,
        'smoking_history'     : 1,
        'bmi'                 : cholesterol,
        'HbA1c_level'         : haemoglobin,
        'blood_glucose_level' : glucose,
        'glucose_risk'        : glucose_risk,
        'hba1c_risk'          : hba1c_risk,
        'combined_risk_score' : combined_risk_score,
        'bmi_risk'            : bmi_risk,
        'age_category'        : age_category,
        'comorbidity_score'   : comorbidity_score,
        'age_bmi_interaction' : age_bmi_interaction
    }

    feature_array = np.array([[features[f] for f in feature_names]])
    scaled_array  = scaler.transform(feature_array)
    return scaled_array


def get_gemini_remarks(full_name, glucose, haemoglobin, cholesterol, prediction):
    # generates professional health remarks based on patient values
    # uses rule-based logic when Gemini API quota is unavailable

    try:
        prompt = f"""
        You are a medical AI assistant for MIRA Healthcare Platform.
        Generate a brief professional health remark for the following patient.

        Patient Name  : {full_name}
        Glucose Level : {glucose} mg/dL
        HbA1c Level   : {haemoglobin}%
        BMI           : {cholesterol}
        ML Prediction : {prediction}

        Write 2-3 sentences only.
        Be professional, clear and helpful.
        Do not use bullet points.
        Do not give a diagnosis — only observations and recommendations.
        """

        response = gemini_client.models.generate_content(
            model='gemini-2.0-flash-lite',
            contents=prompt
        )
        return response.text.strip()

    except Exception:
        # fallback — generate remarks from clinical values
        remarks = []

        if glucose >= 126:
            remarks.append(
                f"Patient {full_name} presents with a fasting glucose level "
                f"of {glucose} mg/dL which is above the diabetic threshold "
                f"of 126 mg/dL."
            )
        elif glucose >= 100:
            remarks.append(
                f"Patient {full_name} presents with a fasting glucose level "
                f"of {glucose} mg/dL which falls within the pre-diabetic range."
            )
        else:
            remarks.append(
                f"Patient {full_name} presents with a fasting glucose level "
                f"of {glucose} mg/dL which is within the normal range."
            )

        if haemoglobin >= 6.5:
            remarks.append(
                f"HbA1c level of {haemoglobin}% indicates poor long-term "
                f"blood sugar control and warrants immediate medical attention."
            )
        elif haemoglobin >= 5.7:
            remarks.append(
                f"HbA1c level of {haemoglobin}% suggests pre-diabetic "
                f"conditions and lifestyle modifications are recommended."
            )
        else:
            remarks.append(
                f"HbA1c level of {haemoglobin}% is within the normal range "
                f"indicating good long-term blood sugar control."
            )

        if prediction == 'Diabetic':
            remarks.append(
                "It is strongly recommended that this patient consult a "
                "healthcare professional for a comprehensive diabetes "
                "management plan including dietary changes and medication review."
            )
        else:
            remarks.append(
                "It is recommended that this patient maintain a healthy "
                "lifestyle with regular exercise, balanced diet, and "
                "routine blood sugar monitoring."
            )

        return ' '.join(remarks)

    


# ── routes ────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    # serves the main HTML page
    return render_template('index.html')


# ── CREATE — add new patient ──────────────────────────────────────────────────
@app.route('/api/patients', methods=['POST'])
def create_patient():
    try:
        data        = request.get_json()
        full_name   = data['full_name']
        dob         = data['dob']
        email       = data['email']
        glucose     = float(data['glucose'])
        haemoglobin = float(data['haemoglobin'])
        cholesterol = float(data['cholesterol'])

        # validate inputs
        if not full_name or not dob or not email:
            return jsonify({'error': 'Name, DOB and email are required'}), 400

        if glucose <= 0 or haemoglobin <= 0 or cholesterol <= 0:
            return jsonify({'error': 'Blood values must be positive numbers'}), 400

        # run ML prediction
        features   = prepare_features(glucose, haemoglobin, cholesterol)
        prediction = ml_model.predict(features)[0]
        result     = 'Diabetic' if prediction == 1 else 'Not Diabetic'

        # get Gemini remarks
        remarks = get_gemini_remarks(
            full_name, glucose, haemoglobin, cholesterol, result
        )

        # save to database
        conn   = get_db()
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO patients
            (full_name, dob, email, glucose, haemoglobin,
             cholesterol, prediction, remarks)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (full_name, dob, email, glucose,
              haemoglobin, cholesterol, result, remarks))
        conn.commit()
        patient_id = cursor.lastrowid
        conn.close()

        return jsonify({
            'message'   : 'Patient added successfully',
            'id'        : patient_id,
            'prediction': result,
            'remarks'   : remarks
        }), 201

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ── READ — get all patients ───────────────────────────────────────────────────
@app.route('/api/patients', methods=['GET'])
def get_patients():
    try:
        conn   = get_db()
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM patients ORDER BY created_at DESC')
        rows   = cursor.fetchall()
        conn.close()

        patients = []
        for row in rows:
            patients.append({
                'id'         : row['id'],
                'full_name'  : row['full_name'],
                'dob'        : row['dob'],
                'email'      : row['email'],
                'glucose'    : row['glucose'],
                'haemoglobin': row['haemoglobin'],
                'cholesterol': row['cholesterol'],
                'prediction' : row['prediction'],
                'remarks'    : row['remarks'],
                'created_at' : row['created_at']
            })

        return jsonify(patients), 200

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ── READ — get single patient ─────────────────────────────────────────────────
@app.route('/api/patients/<int:patient_id>', methods=['GET'])
def get_patient(patient_id):
    try:
        conn   = get_db()
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM patients WHERE id = ?', (patient_id,))
        row    = cursor.fetchone()
        conn.close()

        if row is None:
            return jsonify({'error': 'Patient not found'}), 404

        patient = {
            'id'         : row['id'],
            'full_name'  : row['full_name'],
            'dob'        : row['dob'],
            'email'      : row['email'],
            'glucose'    : row['glucose'],
            'haemoglobin': row['haemoglobin'],
            'cholesterol': row['cholesterol'],
            'prediction' : row['prediction'],
            'remarks'    : row['remarks'],
            'created_at' : row['created_at']
        }

        return jsonify(patient), 200

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ── UPDATE — edit patient ─────────────────────────────────────────────────────
@app.route('/api/patients/<int:patient_id>', methods=['PUT'])
def update_patient(patient_id):
    try:
        data        = request.get_json()
        full_name   = data['full_name']
        dob         = data['dob']
        email       = data['email']
        glucose     = float(data['glucose'])
        haemoglobin = float(data['haemoglobin'])
        cholesterol = float(data['cholesterol'])

        # re-run ML prediction with updated values
        features   = prepare_features(glucose, haemoglobin, cholesterol)
        prediction = ml_model.predict(features)[0]
        result     = 'Diabetic' if prediction == 1 else 'Not Diabetic'

        # get new Gemini remarks
        remarks = get_gemini_remarks(
            full_name, glucose, haemoglobin, cholesterol, result
        )

        conn   = get_db()
        cursor = conn.cursor()
        cursor.execute('''
            UPDATE patients
            SET full_name=?, dob=?, email=?, glucose=?,
                haemoglobin=?, cholesterol=?, prediction=?, remarks=?
            WHERE id=?
        ''', (full_name, dob, email, glucose,
              haemoglobin, cholesterol, result, remarks, patient_id))
        conn.commit()
        conn.close()

        return jsonify({
            'message'   : 'Patient updated successfully',
            'prediction': result,
            'remarks'   : remarks
        }), 200

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ── DELETE — remove patient ───────────────────────────────────────────────────
@app.route('/api/patients/<int:patient_id>', methods=['DELETE'])
def delete_patient(patient_id):
    try:
        conn   = get_db()
        cursor = conn.cursor()
        cursor.execute('DELETE FROM patients WHERE id = ?', (patient_id,))
        conn.commit()
        conn.close()

        return jsonify({'message': 'Patient deleted successfully'}), 200

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ── run app ───────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    app.run(debug=True, port=5000)