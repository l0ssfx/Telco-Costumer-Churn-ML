import pandas as pd


def map_binary_series(s: pd.Series) -> pd.Series:
    '''
    Binary encoding that converts categorical features into 0/1
    '''
    # Unique vales and remove Nan
    vals = list(pd.Series((s.dropna().unique()).astype(str)))
    valset = set(vals)


    # Deterministic mapping 
    # Yes / No
    if valset == {'Yes', 'No'}:
        return s.map({'Yes': 1, 'No': 0}).astype("Int64")
    
    # Gender mapping
    if valset == {'Male', 'Female'}:
        return s.map({'Male': 1, 'Female': 0}).astype("Int64")
    

    # Generic binary encoding 
    if len(vals) == 2:
        sorted_vals = sorted(vals)
        mapping = {sorted_vals[0]: 0, sorted_vals[1]: 1}
        return s.astype(str).map(mapping).astype("Int64")


    # Non-binary featurs
    return s



def build_features(df: pd.DataFrame, target_col: str = "Churn") -> pd.DataFrame:
    '''
    Main feature engeneering function to transform raw to ready-to-ML data.
    Replicate also in the pipeline to ensure prediction accuracy
    '''
    df = df.copy()
    print(f"Starting fetaure engeneering on {df.shape[1]} columns...")

    # 1 STEP : features type
    obj_cols = [c for c in df.select_dtypes(include="object").columns if c != target_col]
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    print(f"Found {len(obj_cols)} categorical and {len(numeric_cols)} numeric columns")
    
    
    # 2 STEP : split Categorical by Cardinality
    # binary encoding or one-hot encoding if > 2
    binary_cols = [c for c in obj_cols if df[c].dropna().nunique == 2]
    multi_cols = [c for c in obj_cols if df[c].dropna().nunique() > 2]

    print(f"Binary features: {len(binary_cols)} | Multi-category features: {len(multi_cols)}")

    if binary_cols:
        print(f"Binary: {binary_cols}")
    if multi_cols:
        print(f"Multi-category: {multi_cols}")

    
    # 3 STEP : binary encoding 
    for c in binary_cols:
        original_dtype = df[c].dtyp
        df[c] = map_binary_series(df[c].astype(str))
        print(f"{c}: {original_dtype} → binary (0/1)")

    # 4 STEP : convert booleans
    bool_cols = df.select_dtypes(include="bool").columns.tolist()
    if bool_cols:
        df[bool_cols] = df[bool_cols].astype("Int64")
        print(f"Booleans to Int: {bool_cols}")

    # 5 STEP : One-hot encoding for multi-cathegorical
    if multi_cols:
        print(f"Applying one-hot encoding to {len(multi_cols)} multi-category columns...")
        original_shape = df.shape

        df = pd.get_dummies(df, columns=multi_cols, drop_first=True)

        new_feature = df.shape[1] - original_shape[1] + len(multi_cols)
        print(f"Generated {new_feature} new feature from {len(multi_cols)} categorical columns")



    # 6 STEP : datatype cleanup
    for c in binary_cols:
        if pd.api.types.is_integer_dtype(df[c]):
            df[c] = df[c].fillna(0).astype(int)

    print(f"Feature engineering complete: {df.shape[1]} final features")
    return df

    