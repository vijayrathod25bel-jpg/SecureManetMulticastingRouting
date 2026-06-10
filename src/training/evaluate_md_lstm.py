import torch
import numpy as np
from sklearn.svm import SVC
from manet_secure_routing.src.training.metrics import calculate_metrics

def evaluate_pytorch_model(model, X_test, y_test, device='cpu'):
    """Evaluates a PyTorch sequence model on the test dataset."""
    model.eval()
    model.to(device)
    
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
    
    with torch.no_grad():
        outputs = model(X_test_tensor)
        probs = outputs.cpu().numpy().flatten()
        
    y_pred = (probs >= 0.5).astype(np.int32)
    metrics = calculate_metrics(y_test, y_pred)
    return metrics, probs

def evaluate_svm_baseline(X_train, y_train, X_test, y_test):
    """Fits and evaluates a standard SVM classifier on flattened sequence features."""
    # Flatten: (batch_size, sequence_length, feature_dim) -> (batch_size, sequence_length * feature_dim)
    X_train_flat = X_train.reshape(X_train.shape[0], -1)
    X_test_flat = X_test.reshape(X_test.shape[0], -1)
    
    print("[SVM Baseline] Fitting SVC classifier (this may take a moment)...")
    clf = SVC(kernel='rbf', C=1.0, probability=True, random_state=42)
    clf.fit(X_train_flat, y_train)
    
    y_pred = clf.predict(X_test_flat)
    probs = clf.predict_proba(X_test_flat)[:, 1]
    
    metrics = calculate_metrics(y_test, y_pred)
    return metrics, probs
