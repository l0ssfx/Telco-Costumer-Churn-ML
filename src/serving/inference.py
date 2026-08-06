"""
INFERENCE PIPELINE

It ensures that serving time feature transformations exactly match training-time transformations, which is critical for model accuracy in produion.

Responsibilities:
1.  Load MLFlow-logged model and feature metadata from training
2.  Apply identical feature transformation used in training
3.  Correct feature ordering for model input
4.  Convert model prediction in user friendly output

Training-serving consistency:
- Uses fixed BINARY_MAP for deterministic binary encoding
- Applies same one-hot encoding with drop_first=True
- Maintains exact feature column order from training
- Handles missing/new categorical values gracefully

Production Deployment:
- MODEL_DIR points to containerized model artifacts
- Feature schema loaded from training-time artifacts
- Optimized for single-row inference (real-time serving)
"""

from pytz import tzinfo
import os   
import pandas as pd
import mlflow

# MODEL LOADING CONFIGURATION
# IMPORTANT: This path is set during Docker container build
# In development: uses local MLflow artifacts
# In production: uses model copied to container at build time

MODEL_DIR = "/app/model"

try: 
    # Load the trained XGBoost model in MLflow pyfunc format
    model = mlflow.pyfunc.load_model(MODEL_DIR)
    print(f"Model loaded successfully from {MODEL_DIR}")
except Exception as e:
    print(f"Error loading model: {e}")
    
    try:
        import glob
        # tru loading from local MLFlow tracking
        local_model_path = glob.glob("./mlruns/*/*/artifacts/model")
        if local_model_path:
            latest_model = max(local_model_path, key = os.path.getmtime)
            model = mlflow.pyfunc.load_model(latest_model)
            MODEL_DIR = latest_model
            print(f"Fallback: Loaded model from {latest_model}")
        else:
            print("Error: No model artifacts found in ./mlruns/ directory")
    except Exception as fallback_error:
        print(f"Error loading model from local MLflow tracking: {e}. Fallback failed: {fallback_error}")

# FEATURE SCHEMA LOADING
# CRITICAL: Load the exact feature column order used during training
# This ensures the model receives features in the expected order

import json

try:
    feature_file_txt = os.path.join(MODEL_DIR, "feature_columns.txt")
    feature_file_json = os.path.join(os.path.dirname(__file__), "..", "..", "artifacts", "feature_columns.json")
    if os.path.exists(feature_file_txt):
        with open(feature_file_txt) as f:
            FEATURE_COLS = [ln.strip() for ln in f if ln.strip()]
    elif os.path.exists(feature_file_json):
        with open(feature_file_json) as f:
            FEATURE_COLS = json.load(f)
    elif os.path.exists("artifacts/feature_columns.json"):
        with open("artifacts/feature_columns.json") as f:
            FEATURE_COLS = json.load(f)
    else:
        raise FileNotFoundError(f"Feature columns file not found in {feature_file_txt} or {feature_file_json}")
    print(f"[OK] Loaded {len(FEATURE_COLS)} feature columns from training")
except Exception as e:
    raise Exception(f"Failed to load feature columns: {e}")


# FEATURE TRANSFORMATION CONSTANTS
# CRITICAL: These mappings must exactly match those used in training
# Any changes here will cause train/serve skew and degrade model performance

# Deterministic binary mapping
BINARY_MAP = {
    "gender": {"Female":0, "Male":1},
    "Partner": {"No": 0, "Yes":1},
    "Dependents": {"No":0, "Yes":1},
    "PhoneService": {"No": 0, "Yes":1},
    "PaperlessBilling": {"No": 0, "Yes":1}
}

# Numeric column that need type coercion
NUMERIC_COLS = ['tenure', 'MonthlyCharges', 'TotalCharges']

def _serve_transformation(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply same feature engineering used during training.
    Critical fro ML production to avoid train\serve skew.

    Transformation Pipeline:
    1. Clean column names and handle data types
    2. Apply deterministic binary encoding (using BINARY_MAP)
    3. One-hot encode remaining categorical features  
    4. Convert boolean columns to integers
    5. Align features with training schema and order
    
    Args:
        df: Single-row DataFrame with raw customer data
        
    Returns:
        DataFrame with features transformed and ordered for model input
        
    IMPORTANT: Any changes to this function must be reflected in training
    feature engineering to maintain consistency.
    """

    df = df.copy()
    
    #cleaning by removing whitespace
    df.columns = df.columns.str.strip()

    # NUMERIC TYPE COERCION
    for c in NUMERIC_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0)


    # BINARY FEATURE ENCODING
    for c, mapping in BINARY_MAP.items():
        if c in df.columns:
            df[c] = (
                df[c]
                .astype(str)
                .str.strip()
                .map(mapping)
                .astype("int64")
                .fillna(0)
                .astype(int)
            )


    # ONE-HOT ENCODING FOR REMAINING CATHEGORICAL FEATURES
    obj_cols = [c for c in df.select_dtypes(include="object").columns]
    if obj_cols:
        df = pd.get_dummies(df, columns=obj_cols, drop_first=True)


    # BOOLEAN TO INTEGER 
    bool_cols = df.select_dtypes(include=bool).columns
    if len(bool_cols)>0:
        df[bool_cols] = df[bool_cols].astype(int)

    # FEATURE ALIGNMENT WITH TRAINING SCHEMA
    # CRITICAL: Ensure features are in exact same order as training
    # Missing features get filled with 0, extra features are dropped
    df = df.reindex(columns=FEATURE_COLS, fill_value=0)


    return df



def predict(input_dict: dict) -> str:
    """
    Main prediction function for customer churn inference

    Complete inference pipeline from raw data to business-friendly prediciton output.
    FastAPI endpoint and Gradio Interface
    
    Pipeline:
    1. Convert input dictionary to DataFrame
    2. Apply feature transformations (identical to training)
    3. Generate model prediction using loaded XGBoost model
    4. Convert prediction to user-friendly string
    
    Args:
        input_dict: Dictionary containing raw customer data with keys matching
                   the CustomerData schema (18 features total)
                   
    Returns:
        Human-readable prediction string:
        - "Likely to churn" for high-risk customers (model prediction = 1)
        - "Not likely to churn" for low-risk customers (model prediction = 0)
    """

    # 1. CONVERTO INPUT TO DATAFRAME
    df = pd.DataFrame([input_dict])

    # 2. APPLY FEATURE ENGINEERING (Identical to training)
    df_enc = _serve_transformation(df)

    # 3. GENERATE PREDICTION
    try:
        preds = model.predict(df_enc)

        #Normalize prediction output to consisten format
        if hasattr(preds, "tolist"):
            preds = preds.tolist() #convert array to list


        #Predcition value for single row input
        if hasattr(preds, "tolist"):
            preds = preds.tolist()  # Convert numpy array to list
            
        # Extract single prediction value (for single-row input)
        if isinstance(preds, (list, tuple)) and len(preds) == 1:
            result = preds[0]
        else:
            result = preds
            
    except Exception as e:
        raise Exception(f"Model prediction failed: {e}")

    # 4. BUSINESS-FRIENDLY OUTPUT FORMATTING
    if result == 1:
        return "Likely to churn"      
    else:
        return "Not likely to churn"