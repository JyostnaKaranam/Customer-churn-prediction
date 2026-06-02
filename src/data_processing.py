import pandas as pd


def load_data(file_path):
    """
    Load dataset from csv file
    """
    df = pd.read_csv("../data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")

    return df


def clean_data(df):
    """
    Clean dataset
    """

    # Replace blank TotalCharges with 0
    df["TotalCharges"] = df["TotalCharges"].replace(" ", 0)

    # Convert TotalCharges to numeric
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"])

    return df