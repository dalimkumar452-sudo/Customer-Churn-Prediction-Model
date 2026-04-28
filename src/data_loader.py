import pandas as pd

def load_raw_data(file_path):
    """Load data from raw folder"""
    return pd.read_csv(file_path)
