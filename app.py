import json
import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify, session
from rag_chatbot import AutoValueRAGChatbot

app = Flask(__name__)
app.secret_key = "autovalue_pk_ai_final_project_secret"

# Load Trained Models
lin_reg = joblib.load("models/linear_regression.pkl")
ridge_reg = joblib.load("models/ridge_regression.pkl")
lasso_reg = joblib.load("models/lasso_regression.pkl")
dnn_model = joblib.load("models/dnn_price_model.pkl")

log_clf = joblib.load("models/logistic_regression_clf.pkl")
dt_clf = joblib.load("models/decision_tree_clf.pkl")
svm_clf = joblib.load("models/support_vector_machine_clf.pkl")

km_bundle = joblib.load("models/kmeans_segmenter.pkl")
with open("models/metrics_report.json") as f:
    metrics_report = json.load(f)

chatbot = AutoValueRAGChatbot()

@app.route("/")
def home():
    return render_template("index.html", metrics=metrics_report)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    car_model = data["car_model"]
    year = int(data["year"])
    mileage = float(data["mileage"])
    engine_cc = int(data["engine_cc"])
    city = data["city"]
    transmission = data["transmission"]
    fuel_type = data["fuel_type"]
    asking_price = float(data["asking_price"])

    input_df = pd.DataFrame([{
        "car_model": car_model,
        "year": year,
        "mileage": mileage,
        "engine_cc": engine_cc,
        "city": city,
        "transmission": transmission,
        "fuel_type": fuel_type
    }])

    # Regression & Deep Neural Network Predictions
    pred_linear = round(float(lin_reg.predict(input_df)[0]), 2)
    pred_ridge = round(float(ridge_reg.predict(input_df)[0]), 2)
    pred_lasso = round(float(lasso_reg.predict(input_df)[0]), 2)
    pred_dnn = round(float(dnn_model.predict(input_df)[0]), 2)

    # Classification Predictions (Deal Evaluation)
    clf_df = input_df.copy()
    clf_df["asking_price_lakhs"] = asking_price

    deal_log = int(log_clf.predict(clf_df)[0])
    deal_dt = int(dt_clf.predict(clf_df)[0])
    deal_svm = int(svm_clf.predict(clf_df)[0])

    votes = deal_log + deal_dt + deal_svm
    final_deal = "Good Deal (Fairly Priced)" if votes >= 2 else "Overpriced Deal"

    # K-Means Clustering Segment
    km_input = km_bundle["scaler"].transform([[year, mileage, engine_cc, pred_dnn]])
    cluster_id = int(km_bundle["kmeans"].predict(km_input)[0])
    segment_name = km_bundle["labels"][cluster_id]

    result = {
        "car_model": car_model,
        "year": year,
        "mileage": int(mileage),
        "asking_price": asking_price,
        "linear_price": pred_linear,
        "ridge_price": pred_ridge,
        "lasso_price": pred_lasso,
        "dnn_price": pred_dnn,
        "deal_status": final_deal,
        "classifiers": {
            "Logistic Regression": "Good Deal" if deal_log == 1 else "Overpriced",
            "Decision Tree": "Good Deal" if deal_dt == 1 else "Overpriced",
            "SVM": "Good Deal" if deal_svm == 1 else "Overpriced"
        },
        "segment": segment_name
    }

    session["last_prediction"] = result
    return jsonify(result)

@app.route("/chat", methods=["POST"])
def chat():
    user_msg = request.json.get("message", "")
    last_pred = session.get("last_prediction", None)
    reply = chatbot.generate_response(user_msg, last_prediction=last_pred)
    return jsonify({"reply": reply})

if __name__ == "__main__":
    app.run(debug=True)