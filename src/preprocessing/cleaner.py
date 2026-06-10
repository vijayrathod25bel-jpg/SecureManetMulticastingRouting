import pandas as pd
import numpy as np

class DataCleaner:
    def __init__(self, name="DataCleaner"):
        self.name = name
        
    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Cleans duplicates, handles missing values and filters invalid rows."""
        # 1. Duplicate removal
        initial_rows = len(df)
        df = df.drop_duplicates()
        duplicates_removed = initial_rows - len(df)
        
        # 2. Handle missing values
        # Fill numeric NaNs with median, categorical NaNs with mode or 'unknown'
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        categorical_cols = df.select_dtypes(exclude=[np.number]).columns
        
        for col in numeric_cols:
            if df[col].isnull().any():
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val)
                
        for col in categorical_cols:
            if df[col].isnull().any():
                mode_val = df[col].mode()
                fill_val = mode_val[0] if not mode_val.empty else 'unknown'
                df[col] = df[col].fillna(fill_val)
                
        # 3. Clean invalid values (like infinite floats)
        for col in numeric_cols:
            df[col] = df[col].replace([np.inf, -np.inf], np.nan)
            if df[col].isnull().any():
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val)
                
        print(f"[{self.name}] Cleaning complete. Removed {duplicates_removed} duplicates. Final size: {len(df)}")
        return df
