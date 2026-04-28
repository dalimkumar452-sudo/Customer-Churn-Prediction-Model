import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def save_visualizations(df, model):
    """
    This function generates and saves industry-standard charts 
    to the 'images/' directory automatically.
    """
    # Create the images folder if it doesn't exist
    if not os.path.exists('images'):
        os.makedirs('images')

    print("📊 Generating Visual Reports...")

    # --- 1. PIE CHART: Churn vs Retained ---
    plt.figure(figsize=(8, 6))
    churn_data = df['churn'].value_counts()
    colors = ['#4db8ff', '#ff6666'] # Blue for Retained, Red for Churn
    
    plt.pie(churn_data, labels=['Retained', 'Churned'], autopct='%1.1f%%', 
            startangle=140, colors=colors, explode=(0.05, 0.05), shadow=True)
    
    plt.title('Customer Churn Distribution Percentage')
    plt.savefig('images/churn_ratio_pie.png')
    plt.close()
    print("✔ Saved: images/churn_ratio_pie.png")


    # --- 2. BAR CHART: Top Drivers (Feature Importance) ---
    plt.figure(figsize=(10, 6))
    
    # Extract feature importance from XGBoost model
    # We drop 'customer_id' and 'churn' to match training features
    features = df.drop(['customer_id', 'churn'], axis=1).columns
    importances = model.feature_importances_
    
    # Create a DataFrame for easy plotting
    feat_importances = pd.Series(importances, index=features)
    
    # Plot top 5 features
    feat_importances.nlargest(5).sort_values().plot(kind='barh', color='#2ecc71')
    
    plt.title('Top 5 Factors Influencing Customer Churn')
    plt.xlabel('Importance Score')
    plt.ylabel('Features')
    plt.tight_layout()
    plt.savefig('images/feature_importance_bar.png')
    plt.close()
    print("✔ Saved: images/feature_importance_bar.png")