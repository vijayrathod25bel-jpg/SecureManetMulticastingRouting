from sklearn.preprocessing import LabelEncoder
import pandas as pd

class CategoricalEncoder:
    def __init__(self):
        self.encoders = {}
        
    def fit_transform(self, df: pd.DataFrame, columns_to_encode) -> pd.DataFrame:
        """Fits LabelEncoder and transforms categorical columns."""
        df_encoded = df.copy()
        for col in columns_to_encode:
            if col in df_encoded.columns:
                le = LabelEncoder()
                df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
                self.encoders[col] = le
        return df_encoded
        
    def transform(self, df: pd.DataFrame, columns_to_encode) -> pd.DataFrame:
        """Transforms pre-fit categorical columns."""
        df_encoded = df.copy()
        for col in columns_to_encode:
            if col in df_encoded.columns and col in self.encoders:
                le = self.encoders[col]
                # Handle unseen labels by mapping them to the first class or a default integer
                # We can do this safely:
                classes = list(le.classes_)
                df_encoded[col] = df_encoded[col].apply(lambda x: x if x in classes else classes[0])
                df_encoded[col] = le.transform(df_encoded[col].astype(str))
        return df_encoded
