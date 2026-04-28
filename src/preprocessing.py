import pandas as pd

def clean_data(df):
    """Basic cleaning logic"""
    df = df.drop_duplicates()
    return df.dropna()
