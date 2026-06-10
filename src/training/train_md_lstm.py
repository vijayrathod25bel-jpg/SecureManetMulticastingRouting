import os
import yaml
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from manet_secure_routing.src.preprocessing.cleaner import DataCleaner
from manet_secure_routing.src.preprocessing.encoder import CategoricalEncoder
from manet_secure_routing.src.preprocessing.scaler import FeatureScaler
from manet_secure_routing.src.preprocessing.sequence_generator import SequenceGenerator
from manet_secure_routing.src.models.md_lstm import MDLSTM
from manet_secure_routing.src.training.metrics import calculate_metrics

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def preprocess_dataset(dataset_name, filepath, test_split=0.2):
    """Loads and preprocesses the dataset, returning train and test sequence arrays."""
    df = pd.read_csv(filepath)
    
    # Downsample large datasets to 30,000 rows for fast and responsive training on CPU
    if len(df) > 30000:
        df = df.sample(n=30000, random_state=42)
    
    # Clean
    cleaner = DataCleaner(name=dataset_name)
    df = cleaner.clean(df)
    
    # Categorical Columns & Label Mapping
    categorical_cols = []
    label_col = 'label'
    
    if dataset_name in ['nsl_kdd', 'kdd99']:
        categorical_cols = ['protocol_type', 'service', 'flag']
        # Map label: normal is 0, others are 1
        df['target_label'] = df['label'].apply(lambda x: 0 if str(x).lower().startswith('normal') else 1)
        label_col = 'target_label'
    elif dataset_name == 'cicids2017':
        # Map label: BENIGN is 0, others are 1
        df['target_label'] = df['Label'].apply(lambda x: 0 if str(x).lower() == 'benign' else 1)
        label_col = 'target_label'
        
    # Drop raw label column
    raw_labels = df[label_col].values
    features_df = df.drop(columns=[col for col in ['label', 'Label', 'target_label'] if col in df.columns])
    
    # Encode categorical features
    if len(categorical_cols) > 0:
        encoder = CategoricalEncoder()
        features_df = encoder.fit_transform(features_df, categorical_cols)
        
    # Scale features
    scaler = FeatureScaler()
    scaled_df = scaler.fit_transform(features_df, features_df.columns)
    
    # Split train/test
    n_samples = len(scaled_df)
    split_idx = int(n_samples * (1.0 - test_split))
    
    X_raw = scaled_df.values
    y_raw = raw_labels
    
    # Sequence generation (window size = 20)
    seq_gen = SequenceGenerator(window_size=20)
    
    X_train_seq, y_train_seq = seq_gen.generate(X_raw[:split_idx], y_raw[:split_idx])
    X_test_seq, y_test_seq = seq_gen.generate(X_raw[split_idx:], y_raw[split_idx:])
    
    return X_train_seq, y_train_seq, X_test_seq, y_test_seq, X_raw.shape[1]

def train_pytorch_model(model, X_train, y_train, X_val, y_val, epochs=15, batch_size=64, lr=0.001, device='cpu'):
    """Trains a PyTorch model and returns the best state dict."""
    model.to(device)
    
    train_dataset = TensorDataset(torch.tensor(X_train), torch.tensor(y_train).unsqueeze(1))
    val_dataset = TensorDataset(torch.tensor(X_val), torch.tensor(y_val).unsqueeze(1))
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    best_loss = float('inf')
    best_weights = None
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * batch_x.size(0)
            
        train_loss /= len(train_loader.dataset)
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item() * batch_x.size(0)
        val_loss /= len(val_loader.dataset)
        
        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f}")
        
        if val_loss < best_loss:
            best_loss = val_loss
            best_weights = model.state_dict().copy()
            
    if best_weights is not None:
        model.load_state_dict(best_weights)
        
    return model
