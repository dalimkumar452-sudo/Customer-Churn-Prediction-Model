import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

# 1. SETUP DIRECTORIES
os.makedirs('data', exist_ok=True)
os.makedirs('models', exist_ok=True)
os.makedirs('images', exist_ok=True)

# 2. SYNTHETIC DATA GENERATION
def generate_data(n=5000):
    np.random.seed(42)
    data = {
        'customer_id': range(1, n + 1),
        'tenure_months': np.random.randint(1, 72, n),
        'monthly_charges': np.random.uniform(20, 120, n),
        'support_tickets': np.random.randint(0, 10, n),
        'usage_drop_pct': np.random.uniform(0, 1, n),
        'is_autopay': np.random.choice([0, 1], n)
    }
    df = pd.DataFrame(data)
    # Logic to create strong churn signals
    logit = (df['support_tickets'] * 0.8) + (df['usage_drop_pct'] * 5.0) - (df['tenure_months'] * 0.1) - 2.0
    prob = 1 / (1 + np.exp(-logit))
    df['churn'] = (prob > 0.5).astype(int)
    df.to_csv('data/customer_data.csv', index=False)
    return df

# 3. ADVANCED VISUALIZATION FUNCTION (4 Graphs)
def save_reports(df, model):
    print("📈 Generating 4-Panel Analysis in 'images/' folder...")
    
    # Set the visual style
    sns.set_theme(style="whitegrid")
    
    # Create a layout for 4 charts (2 rows, 2 columns)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    plt.subplots_adjust(hspace=0.4, wspace=0.3)

    # --- Graph 1: Pie Chart (Churn Distribution) ---
    churn_counts = df['churn'].value_counts()
    axes[0, 0].pie(churn_counts, labels=['Retained', 'Churned'], autopct='%1.1f%%', 
                  colors=['#3498db', '#e74c3c'], startangle=140, explode=(0.05, 0.05))
    axes[0, 0].set_title('Customer Churn Ratio', fontsize=14, fontweight='bold')

    # --- Graph 2: Bar Chart (Feature Importance) ---
    features = ['tenure_months', 'monthly_charges', 'support_tickets', 'usage_drop_pct', 'is_autopay']
    importances = model.feature_importances_
    feat_df = pd.DataFrame({'Feature': features, 'Importance': importances}).sort_values(by='Importance', ascending=False)
    sns.barplot(x='Importance', y='Feature', data=feat_df, ax=axes[0, 1], palette='viridis')
    axes[0, 1].set_title('Top Drivers of Churn', fontsize=14, fontweight='bold')

    # --- Graph 3: Box Plot (Tenure vs Churn) ---
    sns.boxplot(x='churn', y='tenure_months', data=df, ax=axes[1, 0], palette='Set2')
    axes[1, 0].set_title('Impact of Tenure on Churn', fontsize=14, fontweight='bold')
    axes[1, 0].set_xticklabels(['Retained', 'Churned'])

    # --- Graph 4: Correlation Heatmap ---
    corr = df.drop('customer_id', axis=1).corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", ax=axes[1, 1])
    axes[1, 1].set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')

    # Finalize and Save
    plt.savefig('images/analysis_dashboard.png', bbox_inches='tight')
    plt.close()
    print("✔ All 4 graphs saved in 'images/analysis_dashboard.png'")

# 4. MAIN PIPELINE
def run_project():
    df = generate_data()
    X = df[['tenure_months', 'monthly_charges', 'support_tickets', 'usage_drop_pct', 'is_autopay']]
    y = df['churn']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    
    model = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42)
    model.fit(X_train, y_train)
    
    # Performance Report
    y_pred = model.predict(X_test)
    print(f"\n✅ Training Complete! Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}%")
    
    # Save visuals and model
    save_reports(df, model)
    joblib.dump(model, 'models/churn_model.joblib')

if __name__ == "__main__":
    run_project()