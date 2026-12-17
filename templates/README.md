# AutoValue PK: Used Car Price Prediction and Deal Evaluation Using Machine Learning and Deep Neural Networks

## Overview
**AutoValue PK** is an end-to-end Artificial Intelligence web application tailored for the Pakistani used car market. It integrates **Supervised Machine Learning**, **Unsupervised Clustering**, **Deep Neural Networks (DNN)**, and a **Retrieval-Augmented Generation (RAG) AI Chatbot** strictly aligned with our AI course curriculum.

## AI Algorithms Implemented
1. **Price Prediction (Regression):**
   - Multiple Linear Regression
   - Ridge Regression (L2 Regularization)
   - Lasso Regression (L1 Regularization)
   - Deep Neural Network (DNN with ReLU hidden layers)
2. **Deal Evaluation (Classification):**
   - Logistic Regression
   - Decision Tree Classifier (Entropy / Information Gain)
   - Support Vector Machine (SVM)
3. **Market Segmentation (Unsupervised Learning):**
   - K-Means Clustering (Budget, Mid-Range, and Premium/SUV tiers)
4. **Linked AI RAG Chatbot:**
   - TF-IDF & Greedy Best-First Retrieval over a local Pakistani Car Knowledge Base + live session synchronization with the web predictor.

## How to Run Locally
```bash
pip install -r requirements.txt
python generate_data.py
python train_models.py
python app.py