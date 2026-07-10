from pandas import DataFrame
import pandas as pd

def preprocess_data(df: DataFrame, target_col: str = "Churn") -> DataFrame:
    """
    This function will simple clean for churn:
    - trim column names 
    - drop ID 
    - TotalCharges to numerc 
    - map target Churn into 0/1 when needed 
    - simple NA handling
    """

    #remove spaces
    df.columns = df.columns.str.strip()

    #drop id if present 
    for col in ["customerID", "CustomerID", "customer_id"]:
        if col in df.columns:
            df = df.drop(columns=[col])

    #convert string in numeric 0/1
    if target_col in df.columns:
        df[target_col] = df[target_col].map({"Yes":1, "No":0})

    #TotalCharges has blank
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")


    # SeniorCitizen → 0/1
    if "SeniorCitizen" in df.columns:
        df["SeniorCitizen"] = df["SeniorCitizen"].fillna(0).astype(int)


    # Handle NA simple
    '''
    numeric fill with 0
    other leave for encoders to handle 
    '''
    num_cols = df.select_dtypes(include='number').columns
    df[num_cols] = df[num_cols].fillna(0)
    return df

    