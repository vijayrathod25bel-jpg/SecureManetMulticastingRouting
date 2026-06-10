import numpy as np
from sklearn.metrics import confusion_matrix

def calculate_metrics(y_true, y_pred):
    """
    Computes classification performance metrics.
    y_true: 1D numpy array of ground truth binary labels
    y_pred: 1D numpy array of predicted binary labels (0 or 1)
    """
    y_true = np.array(y_true, dtype=np.int32)
    y_pred = np.array(y_pred, dtype=np.int32)
    
    # Calculate confusion matrix components
    # tn, fp, fn, tp
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    
    # Standard metrics
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0 # Same as Recall
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    # F1 Score
    f1_score = 2 * (precision * sensitivity) / (precision + sensitivity) if (precision + sensitivity) > 0 else 0.0
    
    # Matthews Correlation Coefficient (MCC)
    numerator = (tp * tn) - (fp * fn)
    denominator = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = (numerator / denominator * 100.0) if denominator > 0 else 0.0  # Scale to 100 like the paper's tables
    
    # False Positive Rate (FPR) and False Negative Rate (FNR)
    fpr = fp / (tn + fp) if (tn + fp) > 0 else 0.0
    fnr = fn / (tp + fn) if (tp + fn) > 0 else 0.0
    
    return {
        'Accuracy': accuracy * 100.0,
        'Sensitivity': sensitivity * 100.0,
        'Specificity': specificity * 100.0,
        'Precision': precision * 100.0,
        'FPR': fpr * 100.0,
        'FNR': fnr * 100.0,
        'F1-Score': f1_score * 100.0,
        'MCC': mcc
    }
