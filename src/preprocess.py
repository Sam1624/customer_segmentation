from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np

def basic_preprocess(df, cols_to_scale):
    cols_to_scale = [c for c in cols_to_scale if pd.api.types.is_numeric_dtype(df[c])]
    
    if not cols_to_scale:
        return np.array([[]]), df, cols_to_scale, StandardScaler()

    df[cols_to_scale] = df[cols_to_scale].fillna(df[cols_to_scale].mean())

    scaler = StandardScaler()
    X = scaler.fit_transform(df[cols_to_scale])
    
    return X, df, cols_to_scale, scaler