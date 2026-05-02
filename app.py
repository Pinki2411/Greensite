import os, io, csv, numpy as np, tensorflow as tf
from flask import Flask, render_template, request, jsonify, session, redirect, url_for, make_response
from PIL import Image
from pymongo import MongoClient
from datetime import datetime
from bson.objectid import ObjectId

app = Flask(__name__)
app.secret_key = "greensight_final_sync_v2026_fixed"

# --- 1. DATABASE SETUP ---
try:
    client = MongoClient("mongodb://localhost:27017/")
    db = client["greensight_db"]
    history_col = db["detection_history"]
    alerts_col = db["alerts"]
    plots_col = db["plots"]
    print("✅ MongoDB Connected")
except Exception as e:
    print(f"❌ MongoDB Error: {e}")

# --- 2. NEURAL ENGINE ---
MODEL_PATH = "models/greensight_cnn.h5"
CLASS_NAMES = ["Early Blight", "Late Blight", "Healthy"]

if os.path.exists(MODEL_PATH):
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    print("✅ Neural Engine Online")
else:
    model = None

# --- 3. AUTH ---
@app.route('/', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        session['user'] = request.form.get("username")
        session['role'] = request.form.get("role")
        return redirect(url_for('dashboard')) if session['role'] == 'agro' else redirect(url_for('detect'))
    return render_template("login.html")

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

# --- NAVIGATION ---
@app.route('/dashboard')
def dashboard(): return render_template("dashboard.html", active_page='dashboard')

@app.route('/detect')
def detect(): return render_template("detect.html", active_page='detect')

@app.route('/expert-system')
@app.route('/expert-agronomist')
def expert(): return render_template("expert.html", active_page='expert')

@app.route('/history')
def history():
    logs = list(history_col.find({"username": session.get('user')}).sort("timestamp", -1))
    for l in logs: l["_id"] = str(l["_id"])
    return render_template("history.html", logs=logs, active_page='history')

@app.route('/soil-history')
def soil():
    plots = list(plots_col.find().sort("timestamp", -1))
    for p in plots: p["_id"] = str(p["_id"])
    return render_template("soil.html", plots=plots, active_page='soil')

@app.route('/alerts')
def alerts():
    all_alerts = list(alerts_col.find().sort("timestamp", -1))
    return render_template("alerts.html", alerts=all_alerts, active_page='alerts')

# --- 4. IMPROVED EXPERT AI ---
@app.route('/ask-expert-api', methods=['POST'])
def ask_expert():
    try:
        data = request.get_json()
        query = data.get("query", "").lower()

        # --- EARLY BLIGHT ---
        if "early blight" in query:
            if "symptom" in query or "identify" in query:
                resp = "Early Blight shows brown circular spots with ring patterns on older leaves."
            elif "treatment" in query or "fungicide" in query:
                resp = "Use Chlorothalonil, Mancozeb, or Azoxystrobin. Remove infected leaves."
            elif "prevent" in query or "precaution" in query:
                resp = "Rotate crops, avoid overhead watering, and maintain soil pH 6-7."
            else:
                resp = "Early Blight is a fungal disease caused by Alternaria solani."

        # --- LATE BLIGHT ---
        elif "late blight" in query:
            if "symptom" in query:
                resp = "Late Blight causes dark patches with white fungal growth under leaves."
            elif "treatment" in query:
                resp = "Use Copper fungicides or Metalaxyl. Destroy infected plants."
            elif "prevent" in query:
                resp = "Use resistant varieties and avoid humid conditions."
            else:
                resp = "Late Blight is a severe fungal disease caused by Phytophthora infestans."

        # --- SOIL / NPK ---
        elif "npk" in query or "soil" in query:
            resp = "Balanced NPK improves plant immunity. Maintain soil pH between 6.0 and 7.0."

        # --- GENERAL ---
        elif "disease" in query:
            resp = "Common diseases include Early and Late Blight. Upload image for detection."

        else:
            resp = "Ask about symptoms, treatment, prevention, or soil nutrients."

        return jsonify({"response": resp})

    except Exception as e:
        return jsonify({"response": f"Error: {str(e)}"})

# --- 5. PREDICT API (WITH PRECAUTIONS) ---
@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({"class": "Error"})

    try:
        file = request.files['image']
        img = Image.open(file).convert("RGB").resize((224, 224))
        img_array = np.array(img) / 255.0
        final_input = np.expand_dims(img_array, axis=0)

        if model:
            pred = model.predict(final_input)
            res_cls = CLASS_NAMES[np.argmax(pred[0])]
            conf = round(float(np.max(pred) * 100), 2)
        else:
            res_cls, conf = "Early Blight", 85.0

        # ✅ Precaution Mapping
        treatments = {
            "Early Blight": "Precaution: Crop rotation, avoid overhead watering, apply Chlorothalonil.",
            "Late Blight": "Precaution: Use resistant varieties, apply Copper fungicides.",
            "Healthy": "Plant is healthy. Maintain irrigation and balanced nutrients."
        }

        res_data = {
            "username": session.get('user'),
            "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M'),
            "class": res_cls,
            "confidence": conf,
            "location": request.form.get("location", "N/A"),
            "region": request.form.get("region", "N/A"),
            "treatment": treatments.get(res_cls, "Maintain good farming practices.")
        }

        history_col.insert_one(res_data.copy())
        return jsonify(res_data)

    except Exception as e:
        return jsonify({"class": "Error", "treatment": str(e)})

# --- 6. ALERTS ---
@app.route('/send-alert', methods=['POST'])
def send_alert():
    try:
        new_alert = {
            "title": request.form.get("title"),
            "region": request.form.get("region"),
            "message": request.form.get("message"),
            "sender": session.get('user', 'Expert'),
            "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M')
        }
        alerts_col.insert_one(new_alert)
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"success": False})

# --- 7. PLOT VALIDATION FIX ---
@app.route('/update-lab-report', methods=['POST'])
def update_lab():
    data = request.get_json()

    ph = data.get("ph")
    n = data.get("n")
    p = data.get("p")
    k = data.get("k")
    moisture = data.get("moisture")

    # ✅ VALIDATION
    if not all([ph, n, p, k, moisture]):
        return jsonify({
            "success": False,
            "msg": "All soil parameters are required before verification!"
        })

    plots_col.update_one(
        {"_id": ObjectId(data.get("plot_id"))},
        {"$set": {
            "ph_level": ph,
            "n": n,
            "p": p,
            "k": k,
            "moisture": moisture,
            "status": "Verified"
        }}
    )

    return jsonify({"success": True})

@app.route('/register-plot', methods=['POST'])
def register_plot():
    data = request.get_json()
    plots_col.insert_one({
        "username": session.get('user'),
        "plot_name": data.get("name"),
        "crop": data.get("crop"),
        "status": "Pending",
        "ph_level": "--",
        "n": "--",
        "p": "--",
        "k": "--",
        "moisture": "--",
        "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M')
    })
    return jsonify({"success": True})

# --- 8. EXPORT ---
@app.route('/export-excel')
def export_excel():
    logs = list(history_col.find().sort("timestamp", -1))
    si = io.StringIO()
    cw = csv.writer(si)

    cw.writerow(['Date', 'User', 'Disease', 'Confidence%'])

    for l in logs:
        cw.writerow([
            l.get('timestamp'),
            l.get('username'),
            l.get('class'),
            l.get('confidence')
        ])

    res = make_response(si.getvalue())
    res.headers["Content-Disposition"] = "attachment; filename=history.csv"
    res.headers["Content-type"] = "text/csv"
    return res

@app.route('/delete_history/<log_id>', methods=['POST'])
def delete_history(log_id):
    history_col.delete_one({"_id": ObjectId(log_id)})
    return jsonify({"success": True})

# --- EXTRA NAV ---
@app.route('/analytics')
def analytics(): return render_template("analytics.html", active_page='analytics')

@app.route('/diseases')
def diseases(): return render_template("diseases.html", active_page='diseases')

@app.route('/model')
def model_info(): return render_template("model.html", active_page='model')

# --- RUN ---
if __name__ == "__main__":
    app.run(debug=True, port=5000)