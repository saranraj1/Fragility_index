
import os
import sys
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Path setup
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(PROJECT_ROOT, 'src'))

# Import custom modules
from src.fragility_engine import FragilityEngine
from src.metrics_utils import calculate_decision_flip_rate

# Configuration
DATA_PATH = os.path.join(PROJECT_ROOT, 'data', 'raw', 'housing.csv')
MODEL_PATH = os.path.join(PROJECT_ROOT, 'models', 'golden_model.pkl')
REPORTS_DIR = os.path.join(PROJECT_ROOT, 'reports')
FIGURES_DIR = os.path.join(REPORTS_DIR, 'figures')

def ensure_directories():
    os.makedirs(FIGURES_DIR, exist_ok=True)

def main():
    print("Starting Stability Report Execution...")
    ensure_directories()
    
    # Load resources
    if os.path.exists(MODEL_PATH) and os.path.exists(DATA_PATH):
        model = joblib.load(MODEL_PATH)
        df = pd.read_csv(DATA_PATH)
        
        # Preprocess
        df_numeric = df.select_dtypes(include=[np.number]).dropna()
        target_col = 'median_house_value'
        if target_col in df_numeric.columns:
            X = df_numeric.drop(target_col, axis=1)
        else:
            X = df_numeric
            
        print(f"Data Loaded: {X.shape}")
        
        # Initialize Engine
        epsilon = 0.01
        engine = FragilityEngine(model, epsilon=epsilon, n_perturbations=50)
        
        # Compute Flip Rates
        print("Computing Decision Flip Rates...")
        base_preds = model.predict(X)
        
        # This was the failing call - testing the fix with n_perturbations argument
        try:
            X_perturbed = engine.perturb_data(X, n_perturbations=1)[0]
            print("Successfully checked perturbation override.")
        except TypeError as e:
            print(f"FAILED: {e}")
            return

        perturbed_preds = model.predict(X_perturbed)
        
        thresholds = [0.01, 0.05, 0.10, 0.15, 0.20]
        flip_rates = []
        
        print("\nThreshold | Flip Rate")
        print("--- | ---")
        for t in thresholds:
            rate = calculate_decision_flip_rate(base_preds, perturbed_preds, threshold=t)
            flip_rates.append(rate)
            print(f"{t*100}% | {rate:.2%}")
            
        # Plotting
        flip_df = pd.DataFrame({'Threshold': [f"{t*100}%" for t in thresholds], 'Flip Rate': flip_rates})
        
        plt.figure(figsize=(8, 5))
        sns.barplot(x='Threshold', y='Flip Rate', data=flip_df, palette='viridis')
        plt.title('Decision Flip Rate at Different Thresholds')
        plt.ylabel('Proportion of Flipped Decisions')
        plt.xlabel('Change Threshold (%)')
        plt.ylim(0, 1)
        
        vis_path = os.path.join(FIGURES_DIR, 'decision_flip_rate.png')
        plt.savefig(vis_path)
        print(f"\nVisualization saved to {vis_path}")
        
        # Distribution of relative changes
        relative_changes = np.abs(perturbed_preds - base_preds) / (np.abs(base_preds) + 1e-9)
        plt.figure(figsize=(10, 6))
        sns.histplot(relative_changes, bins=50, kde=True, color='purple')
        plt.title('Distribution of Relative Prediction Changes (1% Input Noise)')
        plt.xlabel('Relative Change in Output')
        plt.axvline(x=0.10, color='red', linestyle='--', label='10% Critical Failure')
        plt.legend()
        
        dist_path = os.path.join(FIGURES_DIR, 'relative_change_dist.png')
        plt.savefig(dist_path)
        print(f"Distribution plot saved to {dist_path}")

    else:
        print("Model or Data not found. Skipping execution.")

if __name__ == "__main__":
    main()
