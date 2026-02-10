
"""
Fragility Analysis Metrics
"""
import numpy as np

def calculate_mfi(original_prediction: np.ndarray, pertubed_prediction: np.ndarray, epsilon: float) -> np.ndarray:
    """
    Computes the Model Fragility Index (MFI) for a set of predictions.
    
    MFI = E[ |f(x + e) - f(x)| / |f(x)| * (1/e) ]
    
    Args:
        original_prediction: Array of base predictions.
        pertubed_prediction: Array of predictions from perturbed input.
        epsilon: The magnitude of the relative perturbation (e.g. 0.01).
        
    Returns:
        Array of MFI scores per sample.
    """
    # Safe guard against division by zero
    safe_orig = np.where(original_prediction == 0, 1e-9, original_prediction)
    
    relative_diff = np.abs(pertubed_prediction - original_prediction) / np.abs(safe_orig)
    return relative_diff / epsilon

def calculate_decision_flip_rate(original_prediction: np.ndarray, pertubed_prediction: np.ndarray, threshold: float = 0.1) -> float:
    """
    Calculates the proportion of predictions that flip significantly based on a threshold.
    e.g., if pred changes by > 10%, it's a decision flip.
    
    Args:
        original_prediction: Base predictions.
        pertubed_prediction: Perturbed predictions.
        threshold: The relative change threshold (e.g., 0.1 for 10% change).
        
    Returns:
        Flip rate (0.0 to 1.0).
    """
    safe_orig = np.where(original_prediction == 0, 1e-9, original_prediction)
    relative_change = np.abs(pertubed_prediction - original_prediction) / np.abs(safe_orig)
    
    flips = np.sum(relative_change > threshold)
    return flips / len(original_prediction)

def sensitivity_coefficient(mfi_score: float) -> str:
    """
    Categorizes the sensitivity based on MFI score.
    < 1.0: Robust (Dampening)
    > 5.0: Fragile (Amplifying)
    In between: Moderate.
    """
    if mfi_score < 1.0:
        return "Robust (Dampening)"
    elif mfi_score > 5.0:
        return "Fragile (Amplifying)"
    else:
        return "Moderate"
