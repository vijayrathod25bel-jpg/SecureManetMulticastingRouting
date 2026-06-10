from sklearn.preprocessing import MinMaxScaler
import pandas as pd
import numpy as np

class FeatureScaler:
    def __init__(self):
        self.scaler = MinMaxScaler()
        
    def fit_transform(self, df: pd.DataFrame, columns_to_scale) -> pd.DataFrame:
        """Fits MinMaxScaler and scales target columns."""
        df_scaled = df.copy()
        if len(columns_to_scale) > 0:
            df_scaled[columns_to_scale] = self.scaler.fit_transform(df_scaled[columns_to_scale])
        return df_scaled
        
    def transform(self, df: pd.DataFrame, columns_to_scale) -> pd.DataFrame:
        """Scales target columns using fitted parameters."""
        df_scaled = df.copy()
        if len(columns_to_scale) > 0:
            df_scaled[columns_to_scale] = self.scaler.transform(df_scaled[columns_to_scale])
        return df_scaled
