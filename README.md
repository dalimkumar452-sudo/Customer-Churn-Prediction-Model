# 🚀 Advanced Customer Churn Prediction System
[![Python](https://img.shields.io/badge/Python-3.14-blue.svg)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/Algorithm-XGBoost-orange.svg)](https://xgboost.readthedocs.io/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-green.svg)](https://fastapi.tiangolo.com/)

An end-to-end Machine Learning ecosystem designed to identify at-risk customers using behavior analytics. This system includes a complete pipeline: Automated Data Synthesis -> Feature Engineering -> Model Training -> Real-time API Deployment.

## 📌 Project Overview
Losing a customer costs 5x more than retaining one. This project utilizes the power of **XGBoost** to predict which customers are likely to churn in the next billing cycle, allowing businesses to take proactive retention actions.

### ✨ Key Features:
- **Modular Pipeline:** Clean and industry-standard folder structure.
- **Explainable AI:** Feature importance visualization to understand churn drivers.
- **Automated Analytics:** Generates a 4-panel executive dashboard for stakeholders.
- **Production-Ready API:** Real-time prediction service built with FastAPI.

---

## 📊 Business Intelligence & Visualization
The model automatically outputs high-quality analytical reports to the `images/` directory.

### 1️⃣ Executive Analysis Dashboard
A comprehensive 4-panel view showing the overall health of the customer base.
![Executive Dashboard](images/analysis_dashboard.png)

### 2️⃣ Churn Ratio & Feature Impact
<p align="center">
  <img src="images/churn_pie_chart.png" width="45%" alt="Churn Distribution" />
  <img src="images/feature_importance.png" width="45%" alt="Key Drivers" />
</p>

---

## 🛠️ Technology Stack
- **Engine:** Python 3.14+
- **Data Science:** Pandas, NumPy, Scikit-learn
- **Machine Learning:** XGBoost (Extreme Gradient Boosting)
- **Deployment:** FastAPI, Uvicorn
- **Visualization:** Matplotlib, Seaborn

---

## 📁 Repository Structure
```text
Customer-Churn-Prediction/
├── data/           # Raw and processed datasets
├── images/         # Automated visual reports (Pie, Bar, Dashboard)
├── models/         # Serialized ML models (.joblib)
├── src/            # Modular Python scripts (Loader, Preprocessor)
├── api_service.py  # FastAPI Production Service
├── main.py         # Main training pipeline execution
└── README.md       # Professional documentation
🚀 How to Run locally
Clone the Repo:

Bash
git clone [https://github.com/YOUR_GITHUB_USERNAME/Customer-Churn-Prediction.git](https://github.com/YOUR_GITHUB_USERNAME/Customer-Churn-Prediction.git)
cd Customer-Churn-Prediction
Install Requirements:

Bash
pip install -r requirements.txt
Train & Generate Reports:

Bash
python main.py
Launch API Service:

Bash
uvicorn api_service:app --reload
👨‍💻 Developer
Dalim Kumar

GitHub: https://github.com/dalimkumar452-sudo/Customer-Churn-Prediction-Model.git

Project Scope: Machine Learning / Customer Analytics / Data Engineering