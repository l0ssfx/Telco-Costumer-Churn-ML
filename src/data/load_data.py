from pandas import DataFrame
import pandas as pd
import os

def load_data(file_path: str) -> pd.DataFrame:
    '''
    load csv data into DataFrame

    arg: 
     file_path : path to csv file

    return:
     loaded dataset : pd.dataFrame
    '''
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Sorry file not found: {file_path}")

    return pd.read_csv(file_path)
    