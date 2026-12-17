import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.cluster import KMeans
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score

os.makedirs("models", exist_ok=True)

# 1. Load Dataset
df = pd.read_csv("dataset/pakwheels_used_cars.csv")

features_reg = ["car_model", "year", "mileage", "engine_cc", "city", "transmission", "fuel_type"]
X_reg = df[features_reg]
y_reg = df["fair_price_lakhs"]

cat_cols = ["car_model", "city", "transmission", "fuel_type"]
num_cols = ["year", "mileage", "engine_cc"]

preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ("num", StandardScaler(), num_cols)
])

X_train, X_test, y_train, y_test = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

# 2. Supervised Regression Models (Linear, Ridge, Lasso) & Deep Neural Network (DNN)
reg_models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=2.0),
    "Lasso Regression": Lasso(alpha=0.1),
    "Deep Neural Network (DNN)": MLPRegressor(hidden_layer_sizes=(64, 32, 16), activation="relu", max_iter=500, random_state=42)
}

metrics_report = {"regression": {}, "classification": {}}

for name, model in reg_models.items():
    pipe = Pipeline([("prep", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    mse = round(float(mean_squared_error(y_test, preds)), 3)
    r2 = round(float(r2_score(y_test, preds)) * 100, 2)
    metrics_report["regression"][name] = {"MSE": mse, "R2_Score": r2}
    safe_name = "dnn_price_model" if "DNN" in name else name.lower().replace(" ", "_")
    joblib.dump(pipe, f"models/{safe_name}.pkl")

# 3. Supervised Classification Models for Deal Evaluation (Logistic, Decision Tree, SVM)
features_clf = features_reg + ["asking_price_lakhs"]
X_clf = df[features_clf]
y_clf = df["good_deal"]

clf_preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ("num", StandardScaler(), num_cols + ["asking_price_lakhs"])
])

Xc_train, Xc_test, yc_train, yc_test = train_test_split(X_clf, y_clf, test_size=0.2, random_state=42)

clf_models = {
    "Logistic Regression": LogisticRegression(max_iter=500),
    "Decision Tree (Entropy)": DecisionTreeClassifier(criterion="entropy", max_depth=6, random_state=42),
    "Support Vector Machine (SVM)": SVC(kernel="rbf", probability=True, random_state=42)
}

for name, model in clf_models.items():
    pipe = Pipeline([("prep", clf_preprocessor), ("model", model)])
    pipe.fit(Xc_train, yc_train)
    preds = pipe.predict(Xc_test)
    acc = round(float(accuracy_score(yc_test, preds)) * 100, 2)
    metrics_report["classification"][name] = {"Accuracy": acc}
    safe_name = name.split("(")[0].strip().lower().replace(" ", "_")
    joblib.dump(pipe, f"models/{safe_name}_clf.pkl")

# 4. Unsupervised Learning: K-Means Clustering (Market Segmentation)
kmeans_features = df[["year", "mileage", "engine_cc", "fair_price_lakhs"]]
km_scaler = StandardScaler()
km_scaled = km_scaler.fit_transform(kmeans_features)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["cluster"] = kmeans.fit_predict(km_scaled)

cluster_means = df.groupby("cluster")["fair_price_lakhs"].mean().sort_values()
cluster_map = {
    int(cluster_means.index[0]): "Budget Segment (Economy Cars)",
    int(cluster_means.index[1]): "Mid-Range Family Segment",
    int(cluster_means.index[2]): "Premium / Executive & SUV Segment"
}

joblib.dump({"kmeans": kmeans, "scaler": km_scaler, "labels": cluster_map}, "models/kmeans_segmenter.pkl")

with open("models/metrics_report.json", "w") as f:
    json.dump(metrics_report, f, indent=2)

print("All Syllabus Models Trained & Saved Successfully!")
print(json.dumps(metrics_report, indent=2))