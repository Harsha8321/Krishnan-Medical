import nibabel as nib
import numpy as np
from sklearn.metrics import roc_curve, auc, f1_score, accuracy_score
import matplotlib.pyplot as plt

def load_nifti(path):
    img = nib.load(path)
    data = img.get_fdata()
    return data

def calculate_f1_score(y_true, y_pred):
    """Calculate F1 score between true and predicted masks."""
    return f1_score(y_true.flatten(), y_pred.flatten(), zero_division=0)

def calculate_accuracy(y_true, y_pred):
    """Calculate accuracy between true and predicted masks."""
    return accuracy_score(y_true.flatten(), y_pred.flatten())

def calculate_sensitivity_specificity(y_true, y_pred):
    """Calculate sensitivity and specificity."""
    y_true_flat = y_true.flatten()
    y_pred_flat = y_pred.flatten()
    
    # Calculate confusion matrix components
    tn = np.sum((y_true_flat == 0) & (y_pred_flat == 0))
    tp = np.sum((y_true_flat == 1) & (y_pred_flat == 1))
    fn = np.sum((y_true_flat == 1) & (y_pred_flat == 0))
    fp = np.sum((y_true_flat == 0) & (y_pred_flat == 1))
    
    # Calculate sensitivity (recall/true positive rate)
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    
    # Calculate specificity (true negative rate)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    return sensitivity, specificity

def calculate_roc_curve(y_true, y_prob):
    """Calculate ROC curve and AUC score."""
    fpr, tpr, thresholds = roc_curve(y_true.flatten(), y_prob.flatten())
    roc_auc = auc(fpr, tpr)
    return fpr, tpr, roc_auc, thresholds

def plot_roc_curve(fpr, tpr, roc_auc):
    """Plot ROC curve."""
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random classifier')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('Receiver Operating Characteristic (ROC) Curve')
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    return fig

def calculate_all_metrics(y_true, y_pred, y_prob):
    """Calculate all metrics in one function."""
    metrics = {}
    
    # Basic metrics
    metrics['accuracy'] = calculate_accuracy(y_true, y_pred)
    metrics['f1_score'] = calculate_f1_score(y_true, y_pred)
    
    # Sensitivity and specificity
    sensitivity, specificity = calculate_sensitivity_specificity(y_true, y_pred)
    metrics['sensitivity'] = sensitivity
    metrics['specificity'] = specificity
    
    # ROC curve data
    fpr, tpr, roc_auc, thresholds = calculate_roc_curve(y_true, y_prob)
    metrics['roc_data'] = {
        'fpr': fpr,
        'tpr': tpr,
        'auc': roc_auc,
        'thresholds': thresholds
    }
    
    return metrics
