import os

# 1. Define the directory structure
folders = [
    'data/raw',
    'data/processed',
    'notebooks',
    'src',
    'models',
    'outputs',
    'images'
]

# 2. Define initial files and basic boilerplate code
files = {
    'requirements.txt': (
        "pandas\n"
        "numpy\n"
        "scikit-learn\n"
        "xgboost\n"
        "joblib\n"
        "fastapi\n"
        "uvicorn\n"
        "matplotlib\n"
        "seaborn\n"
        "shap"
    ),
    'src/__init__.py': "",
    'src/data_loader.py': (
        "import pandas as pd\n\n"
        "def load_raw_data(file_path):\n"
        "    \"\"\"Load data from raw folder\"\"\"\n"
        "    return pd.read_csv(file_path)\n"
    ),
    'src/preprocessing.py': (
        "import pandas as pd\n\n"
        "def clean_data(df):\n"
        "    \"\"\"Basic cleaning logic\"\"\"\n"
        "    df = df.drop_duplicates()\n"
        "    return df.dropna()\n"
    ),
    'main.py': (
        "import os\n"
        "from src.data_loader import load_raw_data\n"
        "from src.preprocessing import clean_data\n\n"
        "def run_pipeline():\n"
        "    print(\"--- Starting Churn Prediction Pipeline ---\")\n"
        "    # Your training logic here\n"
        "    print(\"Structure is ready! Add your model training code.\")\n\n"
        "if __name__ == '__main__':\n"
        "    run_pipeline()"
    ),
    '.gitignore': (
        "venv/\n"
        "__pycache__/\n"
        ".env\n"
        "*.joblib\n"
        "*.pkl\n"
        ".ipynb_checkpoints/\n"
        "data/raw/*.csv"
    ),
    'README.md': (
        "# Customer Churn Prediction Model\n\n"
        "## Project Objective\n"
        "Predict which customers are likely to cancel their subscription using Machine Learning.\n\n"
        "## How to Run\n"
        "1. Install dependencies: `pip install -r requirements.txt` \n"
        "2. Train the model: `python main.py` \n"
        "3. Start API: `uvicorn api_service:app --reload`"
    )
}

def create_structure():
    print("🚀 Initializing Project Structure...")
    
    # Create Folders
    for folder in folders:
        os.makedirs(folder, exist_ok=True)
        print(f"Created Directory: {folder}")

    # Create Files
    for file_path, content in files.items():
        with open(file_path, 'w') as f:
            f.write(content)
        print(f"Created File: {file_path}")

    print("\n✅ Success! Your 'Customer-Churn-Prediction' project is ready.")

if __name__ == "__main__":
    create_structure()
    