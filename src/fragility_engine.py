
import numpy as np
import pandas as pd
from typing import Callable, Dict, List, Optional, Union

class FragilityEngine:
    """
    The engine for performing Monte Carlo perturbations on input data
    to stress-test machine learning models.
    """
    
    def __init__(self, model, epsilon: float = 0.01, n_perturbations: int = 100):
        """
        Initialize the Fragility Engine.
        
        Args:
            model: The trained ML model (scikit-learn compatible interface expected).
            epsilon: The magnitude of relative noise (e.g., 0.01 for 1%).
            n_perturbations: Number of stochastic perturbations per sample.
        """
        self.model = model
        self.epsilon = epsilon
        self.n_perturbations = n_perturbations
        
    def perturb_data(self, X: pd.DataFrame, feature_columns: Optional[List[str]] = None, n_perturbations: Optional[int] = None) -> List[pd.DataFrame]:
        """
        Generates noisy versions of the dataset.
        
        Args:
            X: The input dataframe.
            feature_columns: Specific columns to perturb. If None, perturb all numeric columns.
            n_perturbations: Optional override for number of perturbations.
            
        Returns:
            A list of perturbed DataFrames.
        """
        if feature_columns is None:
            feature_columns = X.select_dtypes(include=[np.number]).columns.tolist()
            
        n_pert = n_perturbations if n_perturbations is not None else self.n_perturbations
        perturbed_datasets = []
        
        for _ in range(n_pert):
            X_noisy = X.copy()
            # Apply multiplicative noise: x_new = x * (1 + N(0, epsilon))
            # Or uniform noise within range. Let's use Gaussian centered at 0 with std=epsilon.
            # The prompt says "if humans make typos... 1% error".
            # Common approach: X * (1 + random_noise)
            noise = np.random.normal(0, self.epsilon, size=(len(X), len(feature_columns)))
            X_noisy[feature_columns] = X[feature_columns] * (1 + noise)
            perturbed_datasets.append(X_noisy)
            
        return perturbed_datasets

    def compute_local_stability(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Computes the stability of predictions for each sample in X.
        
        Returns:
            DataFrame with original prediction, mean perturbed prediction, 
            and stability metrics (variation).
        """
        base_preds = self.model.predict(X)
        perturbed_datasets = self.perturb_data(X)
        
        perturb_preds_list = []
        for X_p in perturbed_datasets:
            perturb_preds_list.append(self.model.predict(X_p))
            
        perturb_preds = np.array(perturb_preds_list) # Shape: (n_perturbations, n_samples)
        
        # Calculate variations
        mean_preds = np.mean(perturb_preds, axis=0)
        std_preds = np.std(perturb_preds, axis=0)
        
        # MFI calculation per sample: Average relative change normalized by epsilon
        # MFI = E[ |f(x+e) - f(x)| / f(x) * (1/epsilon) ]
        # We approximate E[...] with the mean over n_perturbations
        
        # Avoid division by zero for base_preds
        safe_base_preds = np.where(base_preds == 0, 1e-9, base_preds)
        
        abs_diff = np.abs(perturb_preds - base_preds)
        relative_diff = abs_diff / np.abs(safe_base_preds)
        mfi_per_sample = np.mean(relative_diff, axis=0) / self.epsilon
        
        results = pd.DataFrame({
            'base_prediction': base_preds,
            'mean_perturbed_prediction': mean_preds,
            'std_dev_prediction': std_preds,
            'mfi_score': mfi_per_sample
        }, index=X.index)
        
        return results

    def feature_sensitivity_analysis(self, X: pd.DataFrame) -> Dict[str, float]:
        """
        Computes the Sensitivity Coefficient (Sf) for each feature.
        Perturbs one feature at a time to isolate its impact.
        """
        feature_columns = X.select_dtypes(include=[np.number]).columns.tolist()
        sensitivity_scores = {}
        
        base_preds = self.model.predict(X)
        safe_base_preds = np.where(base_preds == 0, 1e-9, base_preds)
        
        for feature in feature_columns:
            # Perturb only this feature
            X_noisy = X.copy()
            noise = np.random.normal(0, self.epsilon, size=len(X))
            X_noisy[feature] = X[feature] * (1 + noise)
            
            new_preds = self.model.predict(X_noisy)
            
            # Calculate standard MFI for this specific feature perturbation
            abs_diff = np.abs(new_preds - base_preds)
            relative_diff = abs_diff / np.abs(safe_base_preds)
            sf_score = np.mean(relative_diff) / self.epsilon
            
            sensitivity_scores[feature] = sf_score
            
        return sensitivity_scores
